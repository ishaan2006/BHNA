"""E2 specialist wrapper around a BHNA substrate.

A ``Specialist`` takes ownership of a ``BHNASubstrate`` and exposes one 40-unit
private slice ``[160 + 40*op, 200 + 40*op)`` as the only trainable coordinates.
Shared (general, reserve and readout) parameters stay frozen; the private
slice is trained through ``allowed_masks()`` which describe exactly the
coordinates that may change relative to the parent.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn

from bhna.anchor import CanonicalInterfaceAnchor
from bhna.substrate import BHNASubstrate

OP_DOMAIN: dict[int, str] = {0: "G1", 1: "G1", 2: "G1", 3: "G2", 4: "G2", 5: "G2"}
PRIVATE_WIDTH = 40
GENERAL_END = 160
PRIVATE_END = 400
D_SUBSTRATE = 512
D_MODEL = 64
ANCHOR_DIM = 64
N_COPY_DEFAULT_FRACTION = 0.5
_MASK_KEYS = ("U", "G1", "G2")
_LAYER_PARAMS = ("W1", "b1", "W2")

ALLOCATION_A4: dict[int, tuple[int, int]] = {
    0: (160, 180),
    1: (180, 200),
    2: (200, 220),
    3: (220, 240),
    4: (240, 320),
    5: (320, 400),
}
ALLOCATIONS: dict[str, dict[int, tuple[int, int]] | None] = {
    "e2": None,
    "a4": ALLOCATION_A4,
}


def private_slice(op: int) -> tuple[int, int]:
    """Return the half-open substrate unit range ``[start, end)`` private to ``op``."""
    _check_op(op)
    start = GENERAL_END + PRIVATE_WIDTH * int(op)
    return start, start + PRIVATE_WIDTH


def _check_op(op: int) -> None:
    if isinstance(op, bool) or not isinstance(op, int) or not 0 <= op < len(OP_DOMAIN):
        raise ValueError(f"op must be an int in [0, {len(OP_DOMAIN) - 1}], got {op!r}")


def _validate_masks(masks: Mapping[str, Tensor]) -> dict[str, Tensor]:
    if set(masks.keys()) != set(_MASK_KEYS):
        raise ValueError(f"masks must have exactly keys {_MASK_KEYS}, got {sorted(masks.keys())}")
    out: dict[str, Tensor] = {}
    for key in _MASK_KEYS:
        mask = masks[key]
        if not isinstance(mask, Tensor):
            raise ValueError(f"masks[{key!r}] must be a tensor, got {type(mask).__name__}")
        if mask.dtype != torch.bool:
            raise ValueError(f"masks[{key!r}] must be bool, got {mask.dtype}")
        if tuple(mask.shape) != (GENERAL_END,):
            raise ValueError(f"masks[{key!r}] must have shape ({GENERAL_END},), got {tuple(mask.shape)}")
        out[key] = mask.detach().cpu()
    return out


class Specialist(nn.Module):
    """Private-slice specialist over a frozen-parent BHNA substrate."""

    def __init__(
        self,
        substrate: BHNASubstrate,
        masks: Mapping[str, Tensor],
        op: int,
        seed: int,
        *,
        copy_fraction: float = 0.5,
        outgoing_scale: float = 0.1,
        private: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        _check_op(op)
        masks = _validate_masks(masks)
        if not isinstance(substrate, BHNASubstrate):
            raise ValueError(f"substrate must be a BHNASubstrate, got {type(substrate).__name__}")
        if substrate.d_substrate != D_SUBSTRATE:
            raise ValueError(f"substrate.d_substrate must be {D_SUBSTRATE}, got {substrate.d_substrate}")
        if substrate.general_end != GENERAL_END:
            raise ValueError(f"substrate.general_end must be {GENERAL_END}, got {substrate.general_end}")
        if float(substrate.alpha_V.item()) != 0.0 or float(substrate.alpha_H.item()) != 0.0:
            raise ValueError("Specialist requires alpha_V == alpha_H == 0 in the parent substrate")
        if not 0.0 <= float(copy_fraction) <= 1.0:
            raise ValueError(f"copy_fraction must be in [0, 1], got {copy_fraction}")

        self.substrate = substrate
        self.anchor = CanonicalInterfaceAnchor(dim=ANCHOR_DIM, seed=int(seed))
        self.op = int(op)
        self.seed = int(seed)
        self.domain = OP_DOMAIN[self.op]
        if private is None:
            self.private_start, self.private_end = private_slice(self.op)
        else:
            if len(private) != 2:
                raise ValueError(f"private must be a (start, end) pair, got {private!r}")
            ps, pe = private
            if (
                isinstance(ps, bool)
                or isinstance(pe, bool)
                or not isinstance(ps, int)
                or not isinstance(pe, int)
                or not (GENERAL_END <= ps < pe <= PRIVATE_END)
            ):
                raise ValueError(
                    f"private must satisfy {GENERAL_END} <= start < end <= {PRIVATE_END}, got {private!r}"
                )
            self.private_start, self.private_end = int(ps), int(pe)

        width = self.private_end - self.private_start
        domain_mask = masks[self.domain]
        general_union = masks["U"] | domain_mask
        candidates = torch.nonzero(general_union, as_tuple=False).flatten()
        n_copy = int(round(float(copy_fraction) * width))
        if n_copy > candidates.numel():
            raise ValueError(f"copy count {n_copy} exceeds {candidates.numel()} general candidates")

        active = torch.zeros(D_SUBSTRATE, dtype=torch.float32)
        active[: GENERAL_END] = general_union.to(torch.float32)
        active[self.private_start : self.private_end] = 1.0
        self.register_buffer("active_mask", active)

        one_hot = torch.zeros(D_SUBSTRATE, dtype=torch.float32)
        one_hot[self.private_start : self.private_end] = 1.0

        gen = torch.Generator().manual_seed(int(seed) * 1_000_003 + 97 * self.op + 13)
        source_units = candidates[torch.randperm(candidates.numel(), generator=gen)[:n_copy]]
        self.register_buffer("source_units", source_units.to(torch.int64))

        self._initialize(gen, outgoing_scale=float(outgoing_scale), n_copy=n_copy)
        self._freeze(one_hot)

        self.anchor.requires_grad_(False)

    def _initialize(self, gen: torch.Generator, *, outgoing_scale: float, n_copy: int) -> None:
        ps, pe = self.private_start, self.private_end
        src = self.source_units
        bound_w1 = 1.0 / math.sqrt(self.substrate.d_model)
        bound_w2 = 1.0 / math.sqrt(self.substrate.d_substrate)
        n_fresh = (pe - ps) - n_copy
        with torch.no_grad():
            for layer in self.substrate.layers:
                # Copied units: exact parent rows (W1, b1), scaled outgoing columns (W2).
                if n_copy > 0:
                    layer.W1[ps : ps + n_copy] = layer.W1[src].clone()
                    layer.b1[ps : ps + n_copy] = layer.b1[src].clone()
                    layer.W2[:, ps : ps + n_copy] = outgoing_scale * layer.W2[:, src].clone()
                # Remaining units: fresh draws from the same generator, in layer order.
                if n_fresh > 0:
                    w1_new = torch.empty(n_fresh, self.substrate.d_model).uniform_(
                        -bound_w1, bound_w1, generator=gen
                    )
                    w2_new = torch.empty(self.substrate.d_model, n_fresh).uniform_(
                        -bound_w2, bound_w2, generator=gen
                    )
                    layer.W1[ps + n_copy : pe] = w1_new.to(layer.W1.device, layer.W1.dtype)
                    layer.b1[ps + n_copy : pe] = 0.0
                    layer.W2[:, ps + n_copy : pe] = (outgoing_scale * w2_new).to(
                        layer.W2.device, layer.W2.dtype
                    )

    def _freeze(self, one_hot: Tensor) -> None:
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
        sub.set_trainable_mask(one_hot)

    def allowed_masks(self) -> dict[str, Tensor]:
        """Boolean masks over each trainable layer parameter marking private coordinates."""
        ps, pe = self.private_start, self.private_end
        row_sel = torch.zeros(D_SUBSTRATE, dtype=torch.bool)
        row_sel[ps:pe] = True
        col_sel = row_sel.clone()
        out: dict[str, Tensor] = {}
        for idx in range(len(self.substrate.layers)):
            prefix = f"substrate.layers.{idx}"
            out[f"{prefix}.W1"] = row_sel[:, None].expand(D_SUBSTRATE, D_MODEL).clone()
            out[f"{prefix}.b1"] = row_sel.clone()
            out[f"{prefix}.W2"] = col_sel[None, :].expand(D_MODEL, D_SUBSTRATE).clone()
        return out

    def _check_no_reserves(self) -> None:
        if float(self.substrate.alpha_V.item()) != 0.0 or float(self.substrate.alpha_H.item()) != 0.0:
            raise ValueError("latent requires alpha_V == alpha_H == 0")

    def latent(self, encoded: Tensor) -> Tensor:
        """Return h_A [B, 64]: input stem then each layer under ``active_mask``, without reserves."""
        self._check_no_reserves()
        z = self.substrate.input_stem(encoded)
        for layer in self.substrate.layers:
            z = layer(z, self.active_mask)
        return z

    def forward(self, encoded: Tensor) -> Tensor:
        return self.substrate.readout(self.latent(encoded))

    def forward_with_anchor(self, encoded: Tensor) -> tuple[Tensor, Tensor]:
        h = self.latent(encoded)
        return self.substrate.readout(h), self.anchor(h)

    def active_counts(self) -> tuple[int, int, int]:
        """Return (active_params, total_params, active_flops) for the current ``active_mask``."""
        active_params, total_params = self.substrate.count_params(self.active_mask)
        active_flops = self.substrate.count_active_flops(self.active_mask)
        return int(active_params), int(total_params), int(active_flops)
