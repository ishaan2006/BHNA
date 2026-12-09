"""Masked contiguous neural substrate for BHNA v1.1."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

CANONICAL_IN_DIM = 26
NONE_OP = 6
NUM_OP_CLASSES = 7


def _get_activation(name: str):
    key = str(name).strip().lower()
    if key == "gelu":
        return F.gelu
    if key == "relu":
        return F.relu
    if key == "silu":
        return F.silu
    if key == "tanh":
        return torch.tanh
    raise ValueError(f"Unsupported activation: {name!r}")


def _encode_26d(
    x: torch.Tensor,
    op1: int | torch.Tensor,
    p1: torch.Tensor,
    op2: int | torch.Tensor,
    p2: torch.Tensor,
) -> torch.Tensor:
    """Encode (x, op1, p1, op2, p2) into canonical 26-dim vector without importing bhna.data."""
    if x.ndim < 1 or x.shape[-1] != 4:
        raise ValueError(f"Expected x with trailing dim 4, got shape {tuple(x.shape)}")
    if p1.shape != x.shape:
        raise ValueError(f"Expected p1 shape {tuple(x.shape)}, got {tuple(p1.shape)}")
    if p2.shape != x.shape:
        raise ValueError(f"Expected p2 shape {tuple(x.shape)}, got {tuple(p2.shape)}")

    batch_shape = x.shape[:-1]
    p1_cast = p1.to(device=x.device, dtype=x.dtype)
    p2_cast = p2.to(device=x.device, dtype=x.dtype)

    def _op_onehot(op: int | torch.Tensor) -> torch.Tensor:
        op_t = torch.as_tensor(op, device=x.device, dtype=torch.long)
        if bool(((op_t < 0) | (op_t >= NUM_OP_CLASSES)).any().item()):
            raise ValueError(f"Operation id out of range [0, {NUM_OP_CLASSES - 1}]: {op_t}")
        oh = F.one_hot(op_t, num_classes=NUM_OP_CLASSES).to(dtype=x.dtype)
        if oh.ndim == 1 and len(batch_shape) > 0:
            oh = oh.expand(*batch_shape, NUM_OP_CLASSES)
        elif oh.shape[:-1] != batch_shape:
            raise ValueError(
                f"Operation tensor shape {tuple(op_t.shape)} incompatible with batch shape {batch_shape}"
            )
        return oh

    oh1 = _op_onehot(op1)
    oh2 = _op_onehot(op2)
    return torch.cat([x, oh1, p1_cast, oh2, p2_cast], dim=-1)


class MaskedFFNLayer(nn.Module):
    """Pre-norm residual FFN layer with forward activation masking and dynamic backward gradient hooks."""

    def __init__(self, d_model: int, d_substrate: int, activation: str = "gelu") -> None:
        super().__init__()
        if int(d_model) <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if int(d_substrate) <= 0:
            raise ValueError(f"d_substrate must be positive, got {d_substrate}")

        self.d_model = int(d_model)
        self.d_substrate = int(d_substrate)
        self.activation = str(activation)
        self._act_fn = _get_activation(self.activation)

        self.norm = nn.LayerNorm(self.d_model)
        self.W1 = nn.Parameter(torch.empty(self.d_substrate, self.d_model))
        self.b1 = nn.Parameter(torch.zeros(self.d_substrate))
        self.W2 = nn.Parameter(torch.empty(self.d_model, self.d_substrate))

        nn.init.kaiming_uniform_(self.W1, a=math.sqrt(5))
        nn.init.zeros_(self.b1)
        nn.init.kaiming_uniform_(self.W2, a=math.sqrt(5))

        self.register_buffer("trainable_mask", torch.ones(self.d_substrate, dtype=torch.float32))

        self.W1.register_hook(
            lambda grad: grad * self.trainable_mask.to(device=grad.device, dtype=grad.dtype)[:, None]
        )
        self.b1.register_hook(
            lambda grad: grad * self.trainable_mask.to(device=grad.device, dtype=grad.dtype)
        )
        self.W2.register_hook(
            lambda grad: grad * self.trainable_mask.to(device=grad.device, dtype=grad.dtype)[None, :]
        )

    def forward(
        self,
        z: torch.Tensor,
        active_mask: torch.Tensor,
        return_acts: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if z.ndim < 1 or z.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected z with trailing dim {self.d_model}, got shape {tuple(z.shape)}"
            )
        if active_mask.ndim < 1 or active_mask.shape[-1] != self.d_substrate:
            raise ValueError(
                f"Expected active_mask with trailing dim {self.d_substrate}, got shape {tuple(active_mask.shape)}"
            )
        if active_mask.ndim > 1 and active_mask.shape[:-1] != z.shape[:-1]:
            raise ValueError(
                f"active_mask shape {tuple(active_mask.shape)} is incompatible with z shape {tuple(z.shape)}"
            )

        h = self.norm(z)
        pre_acts = F.linear(h, self.W1, self.b1)
        mask = active_mask.to(device=pre_acts.device, dtype=pre_acts.dtype)
        acts = mask * self._act_fn(pre_acts)
        out = z + F.linear(acts, self.W2, None)
        if return_acts:
            return out, acts
        return out


class ReserveFFN(nn.Module):
    """Standalone reserve FFN block (V_FFN / H_FFN) frozen during Phases 1-4."""

    def __init__(self, d_model: int, hidden_dim: int, activation: str = "gelu") -> None:
        super().__init__()
        if int(d_model) <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if int(hidden_dim) <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")

        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.activation = str(activation)
        self._act_fn = _get_activation(self.activation)

        self.norm = nn.LayerNorm(self.d_model)
        self.W1 = nn.Parameter(torch.empty(self.hidden_dim, self.d_model))
        self.b1 = nn.Parameter(torch.zeros(self.hidden_dim))
        self.W2 = nn.Parameter(torch.empty(self.d_model, self.hidden_dim))

        nn.init.kaiming_uniform_(self.W1, a=math.sqrt(5))
        nn.init.zeros_(self.b1)
        nn.init.kaiming_uniform_(self.W2, a=math.sqrt(5))

        self.requires_grad_(False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.norm(z)
        acts = self._act_fn(F.linear(h, self.W1, self.b1))
        return F.linear(acts, self.W2, None)


class BHNASubstrate(nn.Module):
    """Contiguous masked neural substrate with zero-gated standalone reserve blocks."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        model_cfg = config["model"]
        slices_cfg = config["slices"]

        self.in_dim = int(model_cfg["in_dim"])
        if self.in_dim != CANONICAL_IN_DIM:
            raise ValueError(
                f"BHNASubstrate requires canonical in_dim={CANONICAL_IN_DIM}, got {self.in_dim}"
            )

        self.d_model = int(model_cfg["d_model"])
        self.num_layers = int(model_cfg["num_layers"])
        self.activation = str(model_cfg.get("activation", "gelu"))
        self.d_substrate = int(model_cfg["d_substrate"])
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")

        ga_bounds: Sequence[int] = slices_cfg["general_active"]
        self.general_start = int(ga_bounds[0])
        self.general_end = int(ga_bounds[1])
        if not (0 <= self.general_start < self.general_end <= self.d_substrate):
            raise ValueError(
                f"Invalid general_active slice [{self.general_start}, {self.general_end}] for d_substrate={self.d_substrate}"
            )

        self.v_ffn_units = int(model_cfg.get("V_FFN", 96))
        self.h_ffn_units = int(model_cfg.get("H_FFN", 32))
        alpha_v_init = float(model_cfg.get("alpha_V", 0.0))
        alpha_h_init = float(model_cfg.get("alpha_H", 0.0))

        self.input_stem = nn.Linear(self.in_dim, self.d_model)
        self.layers = nn.ModuleList(
            [
                MaskedFFNLayer(self.d_model, self.d_substrate, activation=self.activation)
                for _ in range(self.num_layers)
            ]
        )
        self.readout = nn.Linear(self.d_model, 4)

        self.V_FFN = ReserveFFN(self.d_model, self.v_ffn_units, activation=self.activation)
        self.H_FFN = ReserveFFN(self.d_model, self.h_ffn_units, activation=self.activation)
        self.V_FFN.requires_grad_(False)
        self.H_FFN.requires_grad_(False)

        self.alpha_V = nn.Parameter(
            torch.tensor(alpha_v_init, dtype=torch.float32),
            requires_grad=False,
        )
        self.alpha_H = nn.Parameter(
            torch.tensor(alpha_h_init, dtype=torch.float32),
            requires_grad=False,
        )

    def get_slice_mask(
        self,
        start: int,
        end: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if not (0 <= int(start) <= int(end) <= self.d_substrate):
            raise ValueError(
                f"Slice bounds [{start}, {end}] out of range for d_substrate={self.d_substrate}"
            )
        target_device = self.layers[0].W1.device if device is None else device
        target_dtype = self.layers[0].W1.dtype if dtype is None else dtype
        mask = torch.zeros(self.d_substrate, device=target_device, dtype=target_dtype)
        if int(end) > int(start):
            mask[int(start) : int(end)] = 1.0
        return mask

    def get_general_mask(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return self.get_slice_mask(self.general_start, self.general_end, device=device, dtype=dtype)

    def set_trainable_mask(self, mask: torch.Tensor) -> None:
        if mask.shape != (self.d_substrate,):
            raise ValueError(
                f"Expected trainable mask of shape ({self.d_substrate},), got {tuple(mask.shape)}"
            )
        for layer in self.layers:
            layer.trainable_mask.copy_(
                mask.to(device=layer.trainable_mask.device, dtype=layer.trainable_mask.dtype)
            )

    def freeze_phase1(self, freeze_readout: bool = True) -> None:
        self.input_stem.requires_grad_(False)
        if freeze_readout:
            self.readout.requires_grad_(False)
        self.V_FFN.requires_grad_(False)
        self.H_FFN.requires_grad_(False)
        self.alpha_V.requires_grad_(False)
        self.alpha_H.requires_grad_(False)

        for layer in self.layers:
            layer.norm.requires_grad_(False)
            layer.trainable_mask.fill_(1.0)
            layer.trainable_mask[: self.general_end] = 0.0

    def forward(
        self,
        x_enc: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_acts: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if x_enc.ndim < 1 or x_enc.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected x_enc with trailing dim {self.in_dim}, got shape {tuple(x_enc.shape)}"
            )
        if mask is None:
            mask = self.get_general_mask(device=x_enc.device, dtype=x_enc.dtype)

        z = self.input_stem(x_enc)
        acts_list: list[torch.Tensor] = []
        for layer in self.layers:
            if return_acts:
                z, acts = layer(z, mask, return_acts=True)
                acts_list.append(acts)
            else:
                z = layer(z, mask, return_acts=False)

        if float(self.alpha_V.item()) != 0.0:
            z = z + self.alpha_V.to(device=z.device, dtype=z.dtype) * self.V_FFN(z)
        if float(self.alpha_H.item()) != 0.0:
            z = z + self.alpha_H.to(device=z.device, dtype=z.dtype) * self.H_FFN(z)

        y_hat = self.readout(z)
        if return_acts:
            return y_hat, acts_list
        return y_hat

    def forward_autoregressive_depth3(
        self,
        x: torch.Tensor,
        op1: int | torch.Tensor,
        p1: torch.Tensor,
        op2: int | torch.Tensor,
        p2: torch.Tensor,
        op3: int | torch.Tensor,
        p3: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        enc1 = _encode_26d(x, op1, p1, op2, p2)
        x_mid = self.forward(enc1, mask=mask, return_acts=False)

        op3_t = torch.as_tensor(op3, device=x.device, dtype=torch.long)
        none_op = torch.full_like(op3_t, fill_value=NONE_OP)
        zeros_p = torch.zeros_like(p3, device=x.device, dtype=x.dtype)
        enc2 = _encode_26d(x_mid, op3_t, p3, none_op, zeros_p)
        return self.forward(enc2, mask=mask, return_acts=False)

    def count_params(self, active_mask: torch.Tensor) -> tuple[int, int]:
        if active_mask.shape != (self.d_substrate,):
            raise ValueError(
                f"Expected active_mask of shape ({self.d_substrate},), got {tuple(active_mask.shape)}"
            )
        total_params = sum(p.numel() for p in self.parameters())
        n_active = int((active_mask > 0).sum().item())

        stem_params = sum(p.numel() for p in self.input_stem.parameters())
        readout_params = sum(p.numel() for p in self.readout.parameters())
        norm_params_per_layer = 2 * self.d_model
        ffn_active_per_layer = n_active * (2 * self.d_model + 1)
        active_params = (
            stem_params
            + self.num_layers * (norm_params_per_layer + ffn_active_per_layer)
            + readout_params
        )

        if float(self.alpha_V.item()) != 0.0:
            active_params += sum(p.numel() for p in self.V_FFN.parameters()) + self.alpha_V.numel()
        if float(self.alpha_H.item()) != 0.0:
            active_params += sum(p.numel() for p in self.H_FFN.parameters()) + self.alpha_H.numel()

        return int(active_params), int(total_params)

    def count_active_flops(self, active_mask: torch.Tensor) -> int:
        if active_mask.shape != (self.d_substrate,):
            raise ValueError(
                f"Expected active_mask of shape ({self.d_substrate},), got {tuple(active_mask.shape)}"
            )
        n_active = int((active_mask > 0).sum().item())

        active_macs = (
            self.in_dim * self.d_model
            + self.num_layers * (2 * n_active * self.d_model)
            + self.d_model * 4
        )
        if float(self.alpha_V.item()) != 0.0:
            active_macs += 2 * self.v_ffn_units * self.d_model
        if float(self.alpha_H.item()) != 0.0:
            active_macs += 2 * self.h_ffn_units * self.d_model

        return int(2 * active_macs)
