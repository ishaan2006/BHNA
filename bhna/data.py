"""Stage 1 R^4 compositional benchmark, deterministic loaders, and algebraic leakage verifier."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

OP_NAMES: tuple[str, ...] = (
    "rotate",
    "scale",
    "shear",
    "translate",
    "project",
    "reflect",
    "NONE",
)
NUM_ACTIVE_OPS: int = 6
NONE_OP: int = 6
IN_DIM: int = 26  # x(4) + onehot(op1)(7) + p1(4) + onehot(op2)(7) + p2(4)

VALID_SPLITS: frozenset[str] = frozenset(
    {"atomic", "familiar", "heldout", "train_mixed", "depth3"}
)

SPLIT_SEED_OFFSETS: dict[str, int] = {
    "atomic": 10_007,
    "familiar": 20_011,
    "heldout": 30_011,
    "train_mixed": 40_009,
    "depth3": 50_021,
    "train_mixed_shuffle": 60_013,
    "leakage_probes": 70_001,
}


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be a non-bool int, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return seed


def _derive_seed(seed: int, key: str) -> int:
    s = _validate_seed(seed)
    return s * 1_000_003 + SPLIT_SEED_OFFSETS[key]


def _validate_op_id(op_id: Any) -> int:
    if isinstance(op_id, bool):
        raise ValueError(f"op_id cannot be bool, got {op_id!r}")
    if isinstance(op_id, torch.Tensor):
        if op_id.ndim != 0 or op_id.dtype == torch.bool or op_id.is_floating_point():
            raise ValueError(f"op_id tensor must be 0-d integer, got {op_id!r}")
        val = int(op_id.item())
    elif isinstance(op_id, int):
        val = op_id
    else:
        try:
            # Handle numpy integer scalars without importing numpy directly
            if hasattr(op_id, "dtype") and "bool" not in str(op_id.dtype) and "int" in str(op_id.dtype):
                val = int(op_id)
            else:
                raise ValueError(f"op_id must be an integer in 0..{NONE_OP}, got {op_id!r}")
        except TypeError as exc:
            raise ValueError(f"op_id must be an integer in 0..{NONE_OP}, got {op_id!r}") from exc
    if val < 0 or val > NONE_OP:
        raise ValueError(f"op_id must be in 0..{NONE_OP}, got {val}")
    return val


def _givens(v: torch.Tensor, i: int, j: int, theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta)
    s = torch.sin(theta)
    vi = v[:, i]
    vj = v[:, j]
    out = v.clone()
    out[:, i] = c * vi - s * vj
    out[:, j] = s * vi + c * vj
    return out


def apply_op(op_id: int, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Apply an R^4 atomic transform (0..5) or NONE (6) to single (4,) or batched (B, 4) vectors."""
    op = _validate_op_id(op_id)
    if x.ndim not in (1, 2) or x.shape[-1] != 4:
        raise ValueError(f"x must have shape (4,) or (B, 4), got {tuple(x.shape)}")
    if p.ndim not in (1, 2) or p.shape[-1] != 4:
        raise ValueError(f"p must have shape (4,) or (B, 4), got {tuple(p.shape)}")

    single = x.ndim == 1
    x_2d = x.unsqueeze(0) if single else x
    p_2d = p.unsqueeze(0) if p.ndim == 1 else p
    p_2d = p_2d.to(device=x_2d.device, dtype=x_2d.dtype)
    if p_2d.shape[0] == 1 and x_2d.shape[0] != 1:
        p_2d = p_2d.expand(x_2d.shape[0], 4)
    elif p_2d.shape[0] != x_2d.shape[0]:
        raise ValueError(
            f"Batch size mismatch between x {tuple(x_2d.shape)} and p {tuple(p_2d.shape)}"
        )

    if x_2d.shape[0] == 0:
        return x_2d.clone()

    if op == 0:  # rotate: 4 coupled Givens planes in SO(4)
        out = _givens(x_2d, 0, 1, 0.5 * p_2d[:, 0])
        out = _givens(out, 2, 3, 0.5 * p_2d[:, 1])
        out = _givens(out, 1, 2, 0.5 * p_2d[:, 2])
        out = _givens(out, 0, 3, 0.5 * p_2d[:, 3])
    elif op == 1:  # scale: anisotropic exp scaling
        out = x_2d * torch.exp(0.35 * p_2d)
    elif op == 2:  # shear: upper-triangular (I + S(p)) x
        out = x_2d.clone()
        out[:, 0] = x_2d[:, 0] + 0.35 * p_2d[:, 0] * x_2d[:, 1] + 0.35 * p_2d[:, 3] * x_2d[:, 3]
        out[:, 1] = x_2d[:, 1] + 0.35 * p_2d[:, 1] * x_2d[:, 2]
        out[:, 2] = x_2d[:, 2] + 0.35 * p_2d[:, 2] * x_2d[:, 3]
    elif op == 3:  # translate
        out = x_2d + 0.5 * p_2d
    elif op in (4, 5):  # project / reflect via guarded Householder
        p_norm2 = (p_2d * p_2d).sum(dim=-1, keepdim=True)
        valid = p_norm2 > 1e-12
        safe_denom = torch.where(valid, p_norm2, torch.ones_like(p_norm2))
        dot_xp = (x_2d * p_2d).sum(dim=-1, keepdim=True)
        proj_vec = torch.where(valid, (dot_xp / safe_denom) * p_2d, torch.zeros_like(x_2d))
        out = x_2d - (2.0 * proj_vec if op == 5 else proj_vec)
    else:  # op == NONE_OP (6)
        out = x_2d.clone()

    return out.squeeze(0) if single else out


def apply_op_batch(op_ids: torch.Tensor, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Apply per-sample op_ids (B,) to batched (B, 4) vectors."""
    if op_ids.ndim != 1 or op_ids.shape[0] != x.shape[0]:
        raise ValueError(
            f"op_ids must have shape ({x.shape[0]},), got {tuple(op_ids.shape)}"
        )
    if op_ids.dtype == torch.bool or op_ids.is_floating_point():
        raise ValueError(f"op_ids must be integer tensor, got {op_ids.dtype}")
    if ((op_ids < 0) | (op_ids > NONE_OP)).any():
        raise ValueError(f"All op_ids must be in 0..{NONE_OP}")

    out = torch.empty_like(x)
    if x.shape[0] == 0:
        return out
    for op_val in range(NONE_OP + 1):
        mask = op_ids == op_val
        if mask.any():
            out[mask] = apply_op(op_val, x[mask], p[mask])
    return out


def _coerce_op_tensor(op: int | torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
    if isinstance(op, torch.Tensor):
        if op.dtype == torch.bool or op.is_floating_point():
            raise ValueError(f"op tensor must be integer, got {op.dtype}")
        if op.ndim == 0:
            val = _validate_op_id(op)
            return torch.full((batch_size,), val, dtype=torch.long, device=device)
        if op.ndim == 1 and op.shape[0] == batch_size:
            if ((op < 0) | (op > NONE_OP)).any():
                raise ValueError(f"All op_ids must be in 0..{NONE_OP}")
            return op.to(device=device, dtype=torch.long)
        raise ValueError(f"op tensor must be 0-d or ({batch_size},), got {tuple(op.shape)}")
    val = _validate_op_id(op)
    return torch.full((batch_size,), val, dtype=torch.long, device=device)


def encode_sample(
    x: torch.Tensor,
    op1: int | torch.Tensor,
    p1: torch.Tensor,
    op2: int | torch.Tensor,
    p2: torch.Tensor,
) -> torch.Tensor:
    """Encode (x, op1, p1, op2, p2) into canonical 26-dim [x(4), onehot(op1)(7), p1(4), onehot(op2)(7), p2(4)]."""
    if x.ndim not in (1, 2) or x.shape[-1] != 4:
        raise ValueError(f"x must have shape (4,) or (B, 4), got {tuple(x.shape)}")
    single = x.ndim == 1
    x_2d = x.unsqueeze(0) if single else x
    B = x_2d.shape[0]

    p1_2d = p1.unsqueeze(0) if p1.ndim == 1 else p1
    p2_2d = p2.unsqueeze(0) if p2.ndim == 1 else p2
    if p1_2d.shape != (B, 4):
        if p1_2d.shape == (1, 4):
            p1_2d = p1_2d.expand(B, 4)
        else:
            raise ValueError(f"p1 must have shape ({B}, 4), got {tuple(p1_2d.shape)}")
    if p2_2d.shape != (B, 4):
        if p2_2d.shape == (1, 4):
            p2_2d = p2_2d.expand(B, 4)
        else:
            raise ValueError(f"p2 must have shape ({B}, 4), got {tuple(p2_2d.shape)}")

    if single:
        if isinstance(op1, torch.Tensor) and op1.ndim > 0:
            raise ValueError(f"Scalar op1 expected for 1D x, got shape {tuple(op1.shape)}")
        if isinstance(op2, torch.Tensor) and op2.ndim > 0:
            raise ValueError(f"Scalar op2 expected for 1D x, got shape {tuple(op2.shape)}")

    op1_t = _coerce_op_tensor(op1, B, x_2d.device)
    op2_t = _coerce_op_tensor(op2, B, x_2d.device)

    oh1 = F.one_hot(op1_t, num_classes=NONE_OP + 1).to(dtype=x_2d.dtype)
    oh2 = F.one_hot(op2_t, num_classes=NONE_OP + 1).to(dtype=x_2d.dtype)

    encoded = torch.cat(
        [
            x_2d,
            oh1,
            p1_2d.to(device=x_2d.device, dtype=x_2d.dtype),
            oh2,
            p2_2d.to(device=x_2d.device, dtype=x_2d.dtype),
        ],
        dim=-1,
    )
    return encoded.squeeze(0) if single else encoded


def get_cyclic_splits(
    familiar_offsets: Sequence[int] = (1, 2, 3),
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Partition the 30 ordered distinct active-op pairs into (familiar_pairs, heldout_pairs)."""
    fam_set: set[int] = set()
    for offset in familiar_offsets:
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise ValueError(f"familiar_offsets must contain ints in 1..5, got {offset!r}")
        if offset < 1 or offset >= NUM_ACTIVE_OPS:
            raise ValueError(f"Offset must be in 1..{NUM_ACTIVE_OPS - 1}, got {offset}")
        fam_set.add(offset)

    familiar_pairs: list[tuple[int, int]] = []
    heldout_pairs: list[tuple[int, int]] = []
    for a in range(NUM_ACTIVE_OPS):
        for b in range(NUM_ACTIVE_OPS):
            if a == b:
                continue
            d = (b - a) % NUM_ACTIVE_OPS
            if d in fam_set:
                familiar_pairs.append((a, b))
            else:
                heldout_pairs.append((a, b))
    return familiar_pairs, heldout_pairs


def _sample_params(
    n: int,
    dim: int,
    min_norm: float,
    gen: torch.Generator,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if n == 0:
        return torch.empty((0, dim), dtype=dtype)
    p = torch.empty((n, dim), dtype=dtype).uniform_(-1.0, 1.0, generator=gen)
    if min_norm <= 0.0:
        return p

    for _ in range(16):
        mask = p.norm(dim=-1) < min_norm
        if not mask.any():
            return p
        n_bad = int(mask.sum().item())
        p[mask] = torch.empty((n_bad, dim), dtype=dtype).uniform_(-1.0, 1.0, generator=gen)

    # Vectorized fallback if min_norm exceeds typical Uniform(-1, 1)^4 norms
    norms = p.norm(dim=-1, keepdim=True)
    bad = norms.squeeze(-1) < min_norm
    if bad.any():
        bad_norms = norms[bad]
        zero_mask = bad_norms.squeeze(-1) < 1e-8
        if zero_mask.any():
            fallback = torch.zeros((int(zero_mask.sum().item()), dim), dtype=dtype)
            fallback[:, 0] = 1.0
            bad_p = p[bad]
            bad_p[zero_mask] = fallback
            p[bad] = bad_p
            bad_norms = p[bad].norm(dim=-1, keepdim=True)
        p[bad] = p[bad] / bad_norms * (min_norm * 1.0001)
    return p


class CompositionalDataset(Dataset):
    """Deterministic R^4 compositional transform dataset."""

    def __init__(
        self,
        split: str,
        n_samples: int,
        seed: int,
        familiar_offsets: Sequence[int] = (1, 2, 3),
        min_param_norm: float = 0.25,
        atomic_ratio: float = 0.5,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {sorted(VALID_SPLITS)}")
        if isinstance(n_samples, bool) or not isinstance(n_samples, int):
            raise TypeError(f"n_samples must be a non-bool int, got {type(n_samples).__name__}")
        if n_samples < 0:
            raise ValueError(f"n_samples must be non-negative, got {n_samples}")
        if min_param_norm < 0.0:
            raise ValueError(f"min_param_norm must be >= 0, got {min_param_norm}")
        if not (0.0 <= atomic_ratio <= 1.0):
            raise ValueError(f"atomic_ratio must be in [0, 1], got {atomic_ratio}")

        _validate_seed(seed)
        self.split = split
        self.n_samples = n_samples
        self.seed = seed
        self.familiar_offsets = tuple(familiar_offsets)
        self.min_param_norm = float(min_param_norm)
        self.atomic_ratio = float(atomic_ratio)

        familiar_pairs, heldout_pairs = get_cyclic_splits(self.familiar_offsets)
        gen = torch.Generator().manual_seed(_derive_seed(seed, split))

        if split == "depth3":
            self._init_depth3(n_samples, gen)
        elif split == "atomic":
            x = torch.randn((n_samples, 4), generator=gen, dtype=torch.float32)
            self.x_enc, self.y, self.op1, self.p1, self.op2, self.p2 = self._build_atomic(
                x, gen
            )
        elif split == "familiar":
            if n_samples > 0 and not familiar_pairs:
                raise ValueError("familiar split requested with empty familiar_pairs")
            x = torch.randn((n_samples, 4), generator=gen, dtype=torch.float32)
            self.x_enc, self.y, self.op1, self.p1, self.op2, self.p2 = self._build_pairs(
                x, familiar_pairs, gen
            )
        elif split == "heldout":
            if n_samples > 0 and not heldout_pairs:
                raise ValueError("heldout split requested with empty heldout_pairs")
            x = torch.randn((n_samples, 4), generator=gen, dtype=torch.float32)
            self.x_enc, self.y, self.op1, self.p1, self.op2, self.p2 = self._build_pairs(
                x, heldout_pairs, gen
            )
        else:  # train_mixed
            n_atomic = int(round(n_samples * self.atomic_ratio))
            n_familiar = n_samples - n_atomic
            if n_familiar > 0 and not familiar_pairs:
                raise ValueError("train_mixed familiar portion requested with empty familiar_pairs")
            x_a = torch.randn((n_atomic, 4), generator=gen, dtype=torch.float32)
            enc_a, y_a, op1_a, p1_a, op2_a, p2_a = self._build_atomic(x_a, gen)
            x_f = torch.randn((n_familiar, 4), generator=gen, dtype=torch.float32)
            enc_f, y_f, op1_f, p1_f, op2_f, p2_f = self._build_pairs(x_f, familiar_pairs, gen)

            x_enc = torch.cat([enc_a, enc_f], dim=0)
            y = torch.cat([y_a, y_f], dim=0)
            op1 = torch.cat([op1_a, op1_f], dim=0)
            p1 = torch.cat([p1_a, p1_f], dim=0)
            op2 = torch.cat([op2_a, op2_f], dim=0)
            p2 = torch.cat([p2_a, p2_f], dim=0)

            if n_samples > 0:
                perm = torch.randperm(n_samples, generator=gen)
                x_enc = x_enc[perm]
                y = y[perm]
                op1 = op1[perm]
                p1 = p1[perm]
                op2 = op2[perm]
                p2 = p2[perm]

            self.x_enc = x_enc
            self.y = y
            self.op1 = op1
            self.p1 = p1
            self.op2 = op2
            self.p2 = p2
            self.n_atomic = n_atomic
            self.n_familiar = n_familiar

    def _build_atomic(
        self, x: torch.Tensor, gen: torch.Generator
    ) -> tuple[torch.Tensor, ...]:
        n = x.shape[0]
        if n == 0:
            return (
                torch.empty((0, IN_DIM), dtype=torch.float32),
                torch.empty((0, 4), dtype=torch.float32),
                torch.empty((0,), dtype=torch.long),
                torch.empty((0, 4), dtype=torch.float32),
                torch.empty((0,), dtype=torch.long),
                torch.empty((0, 4), dtype=torch.float32),
            )
        op1 = torch.randint(0, NUM_ACTIVE_OPS, (n,), generator=gen, dtype=torch.long)
        p1 = _sample_params(n, 4, self.min_param_norm, gen)
        op2 = torch.full((n,), NONE_OP, dtype=torch.long)
        p2 = torch.zeros((n, 4), dtype=torch.float32)
        y = apply_op_batch(op1, x, p1)
        x_enc = encode_sample(x, op1, p1, op2, p2)
        return x_enc, y, op1, p1, op2, p2

    def _build_pairs(
        self, x: torch.Tensor, pairs: list[tuple[int, int]], gen: torch.Generator
    ) -> tuple[torch.Tensor, ...]:
        n = x.shape[0]
        if n == 0:
            return (
                torch.empty((0, IN_DIM), dtype=torch.float32),
                torch.empty((0, 4), dtype=torch.float32),
                torch.empty((0,), dtype=torch.long),
                torch.empty((0, 4), dtype=torch.float32),
                torch.empty((0,), dtype=torch.long),
                torch.empty((0, 4), dtype=torch.float32),
            )
        pair_tensor = torch.tensor(pairs, dtype=torch.long)
        idx = torch.randint(0, len(pairs), (n,), generator=gen, dtype=torch.long)
        chosen = pair_tensor[idx]
        op1 = chosen[:, 0]
        op2 = chosen[:, 1]
        p1 = _sample_params(n, 4, self.min_param_norm, gen)
        p2 = _sample_params(n, 4, self.min_param_norm, gen)
        x_mid = apply_op_batch(op1, x, p1)
        y = apply_op_batch(op2, x_mid, p2)
        x_enc = encode_sample(x, op1, p1, op2, p2)
        return x_enc, y, op1, p1, op2, p2

    def _init_depth3(self, n_samples: int, gen: torch.Generator) -> None:
        if n_samples == 0:
            self.x = torch.empty((0, 4), dtype=torch.float32)
            self.op1 = torch.empty((0,), dtype=torch.long)
            self.p1 = torch.empty((0, 4), dtype=torch.float32)
            self.op2 = torch.empty((0,), dtype=torch.long)
            self.p2 = torch.empty((0, 4), dtype=torch.float32)
            self.op3 = torch.empty((0,), dtype=torch.long)
            self.p3 = torch.empty((0, 4), dtype=torch.float32)
            self.y = torch.empty((0, 4), dtype=torch.float32)
            return

        triples = torch.tensor(
            [
                (a, b, c)
                for a in range(NUM_ACTIVE_OPS)
                for b in range(NUM_ACTIVE_OPS)
                for c in range(NUM_ACTIVE_OPS)
                if a != b and b != c and a != c
            ],
            dtype=torch.long,
        )
        idx = torch.randint(0, len(triples), (n_samples,), generator=gen, dtype=torch.long)
        chosen = triples[idx]
        self.x = torch.randn((n_samples, 4), generator=gen, dtype=torch.float32)
        self.op1 = chosen[:, 0]
        self.op2 = chosen[:, 1]
        self.op3 = chosen[:, 2]
        self.p1 = _sample_params(n_samples, 4, self.min_param_norm, gen)
        self.p2 = _sample_params(n_samples, 4, self.min_param_norm, gen)
        self.p3 = _sample_params(n_samples, 4, self.min_param_norm, gen)
        y1 = apply_op_batch(self.op1, self.x, self.p1)
        y2 = apply_op_batch(self.op2, y1, self.p2)
        self.y = apply_op_batch(self.op3, y2, self.p3)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        if self.split == "depth3":
            return (
                self.x[idx],
                self.op1[idx],
                self.p1[idx],
                self.op2[idx],
                self.p2[idx],
                self.op3[idx],
                self.p3[idx],
                self.y[idx],
            )
        return (self.x_enc[idx], self.y[idx])


def make_dataloaders(seed: int, config: dict[str, Any]) -> dict[str, DataLoader]:
    """Build deterministic DataLoaders for train_mixed, atomic, familiar, heldout, and depth3."""
    _validate_seed(seed)
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})

    if "in_dim" in model_cfg and int(model_cfg["in_dim"]) != IN_DIM:
        raise ValueError(f"Expected model.in_dim == {IN_DIM}, got {model_cfg['in_dim']}")

    familiar_offsets = tuple(data_cfg.get("familiar_offsets", (1, 2, 3)))
    min_param_norm = float(data_cfg.get("min_param_norm", 0.25))
    atomic_ratio = float(data_cfg.get("atomic_ratio", 0.5))
    n_train = int(data_cfg.get("n_train", 60000))
    n_eval = int(data_cfg.get("n_eval", 4000))
    num_workers = int(data_cfg.get("num_workers", 0))
    batch_size = int(train_cfg.get("batch_size", 256))

    ds_train = CompositionalDataset(
        split="train_mixed",
        n_samples=n_train,
        seed=seed,
        familiar_offsets=familiar_offsets,
        min_param_norm=min_param_norm,
        atomic_ratio=atomic_ratio,
    )
    shuffle_gen = torch.Generator().manual_seed(_derive_seed(seed, "train_mixed_shuffle"))
    loaders: dict[str, DataLoader] = {
        "train_mixed": DataLoader(
            ds_train,
            batch_size=batch_size,
            shuffle=True,
            generator=shuffle_gen,
            num_workers=num_workers,
            drop_last=False,
        )
    }

    for split in ("atomic", "familiar", "heldout", "depth3"):
        ds = CompositionalDataset(
            split=split,
            n_samples=n_eval,
            seed=seed,
            familiar_offsets=familiar_offsets,
            min_param_norm=min_param_norm,
            atomic_ratio=atomic_ratio,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
        )
    return loaders


def _eval_pair_and_jacobian(
    op1: int,
    op2: int,
    x: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    jac_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate y = op2(op1(x, p1), p2) and central-diff J_{x, p1, p2} in float64."""
    n = x.shape[0]
    y = apply_op(op2, apply_op(op1, x, p1), p2)
    jac = torch.empty((n, 4, 12), dtype=torch.float64)

    for k in range(4):
        dx = torch.zeros_like(x)
        dx[:, k] = jac_eps
        yp = apply_op(op2, apply_op(op1, x + dx, p1), p2)
        ym = apply_op(op2, apply_op(op1, x - dx, p1), p2)
        jac[:, :, k] = (yp - ym) / (2.0 * jac_eps)

    for k in range(4):
        dp = torch.zeros_like(p1)
        dp[:, k] = jac_eps
        yp = apply_op(op2, apply_op(op1, x, p1 + dp), p2)
        ym = apply_op(op2, apply_op(op1, x, p1 - dp), p2)
        jac[:, :, 4 + k] = (yp - ym) / (2.0 * jac_eps)

    for k in range(4):
        dp = torch.zeros_like(p2)
        dp[:, k] = jac_eps
        yp = apply_op(op2, apply_op(op1, x, p1), p2 + dp)
        ym = apply_op(op2, apply_op(op1, x, p1), p2 - dp)
        jac[:, :, 8 + k] = (yp - ym) / (2.0 * jac_eps)

    return y, jac


def verify_no_algebraic_leakage(
    familiar_offsets: Sequence[int] = (1, 2, 3),
    n_probes: int = 32,
    seed: int = 0,
    atol: float = 1e-3,
    jac_eps: float = 1e-4,
    raise_on_leak: bool = True,
) -> dict[str, Any]:
    """Verify no held-out pair algebraically collapses onto any familiar pair under (p1, p2) or (p2, p1)."""
    _validate_seed(seed)
    if n_probes < 1:
        raise ValueError(f"n_probes must be >= 1, got {n_probes}")
    if atol <= 0.0:
        raise ValueError(f"atol must be > 0, got {atol}")
    if jac_eps <= 0.0:
        raise ValueError(f"jac_eps must be > 0, got {jac_eps}")

    familiar_pairs, heldout_pairs = get_cyclic_splits(tuple(familiar_offsets))
    if not familiar_pairs or not heldout_pairs:
        return {
            "passed": True,
            "leaked": False,
            "leaks": [],
            "equivalent_pairs": [],
            "n_familiar": len(familiar_pairs),
            "n_heldout": len(heldout_pairs),
            "n_probes": n_probes,
            "min_output_diff": float("inf"),
            "min_jx_unswapped_diff": float("inf"),
            "min_full_jacobian_diff": float("inf"),
            "jx_only_collisions": [],
        }

    gen = torch.Generator().manual_seed(_derive_seed(seed, "leakage_probes"))
    x = torch.randn((n_probes, 4), generator=gen, dtype=torch.float64)
    p1 = _sample_params(n_probes, 4, 0.25, gen, dtype=torch.float64)
    p2 = _sample_params(n_probes, 4, 0.25, gen, dtype=torch.float64)

    fam_evals: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {
        pair: _eval_pair_and_jacobian(pair[0], pair[1], x, p1, p2, jac_eps)
        for pair in familiar_pairs
    }
    held_noswap: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {
        pair: _eval_pair_and_jacobian(pair[0], pair[1], x, p1, p2, jac_eps)
        for pair in heldout_pairs
    }
    # Swapped parameter order (p2, p1): reorder Jacobian columns [x(0:4), p1(8:12), p2(4:8)]
    swap_cols = [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7]
    held_swap: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    for pair in heldout_pairs:
        y_s, j_s = _eval_pair_and_jacobian(pair[0], pair[1], x, p2, p1, jac_eps)
        held_swap[pair] = (y_s, j_s[:, :, swap_cols])

    min_output_diff = float("inf")
    min_jx_unswapped_diff = float("inf")
    min_full_jacobian_diff = float("inf")
    leaks: list[dict[str, Any]] = []
    equivalent_pairs: list[tuple[tuple[int, int], tuple[int, int], str]] = []
    jx_only_collisions: list[dict[str, Any]] = []

    for f_pair, (y_f, j_f) in fam_evals.items():
        for h_pair in heldout_pairs:
            y_h, j_h = held_noswap[h_pair]
            out_diff = float((y_f - y_h).abs().max().item())
            jx_diff = float((j_f[:, :, :4] - j_h[:, :, :4]).abs().max().item())
            jfull_diff = float((j_f - j_h).abs().max().item())

            y_hs, j_hs = held_swap[h_pair]
            out_diff_s = float((y_f - y_hs).abs().max().item())
            jx_diff_s = float((j_f[:, :, :4] - j_hs[:, :, :4]).abs().max().item())
            jfull_diff_s = float((j_f - j_hs).abs().max().item())

            min_output_diff = min(min_output_diff, out_diff, out_diff_s)
            min_jx_unswapped_diff = min(min_jx_unswapped_diff, jx_diff)
            min_full_jacobian_diff = min(min_full_jacobian_diff, jfull_diff, jfull_diff_s)

            if jx_diff_s < atol and out_diff_s >= atol and jfull_diff_s >= atol:
                jx_only_collisions.append(
                    {
                        "familiar": f_pair,
                        "heldout": h_pair,
                        "order": "swapped",
                        "jx_margin": jx_diff_s,
                        "out_margin": out_diff_s,
                        "full_jacobian_margin": jfull_diff_s,
                    }
                )

            if out_diff < atol or jfull_diff < atol:
                leaks.append(
                    {
                        "familiar": f_pair,
                        "heldout": h_pair,
                        "order": "unswapped",
                        "output_diff": out_diff,
                        "full_jacobian_diff": jfull_diff,
                    }
                )
                equivalent_pairs.append((f_pair, h_pair, "unswapped"))

            if out_diff_s < atol or jfull_diff_s < atol:
                leaks.append(
                    {
                        "familiar": f_pair,
                        "heldout": h_pair,
                        "order": "swapped",
                        "output_diff": out_diff_s,
                        "full_jacobian_diff": jfull_diff_s,
                    }
                )
                equivalent_pairs.append((f_pair, h_pair, "swapped"))

    leaked = len(leaks) > 0
    result: dict[str, Any] = {
        "passed": not leaked,
        "leaked": leaked,
        "leaks": leaks,
        "equivalent_pairs": equivalent_pairs,
        "n_familiar": len(familiar_pairs),
        "n_heldout": len(heldout_pairs),
        "n_probes": n_probes,
        "min_output_diff": min_output_diff,
        "min_jx_unswapped_diff": min_jx_unswapped_diff,
        "min_full_jacobian_diff": min_full_jacobian_diff,
        "jx_only_collisions": jx_only_collisions,
    }
    if leaked and raise_on_leak:
        raise ValueError(
            f"Algebraic leakage detected across {len(leaks)} pair/order combination(s): {leaks[:3]}"
        )
    return result


def compute_r2(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Compute coefficient of determination R^2 across flattened targets."""
    y_t = y_true.to(dtype=torch.float64)
    y_p = y_pred.to(dtype=torch.float64)
    ss_res = float(((y_t - y_p) ** 2).sum().item())
    ss_tot = float(((y_t - y_t.mean(dim=0, keepdim=True)) ** 2).sum().item())
    return float(1.0 - ss_res / max(ss_tot, 1e-12))
