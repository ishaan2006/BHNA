"""Bitwise parent-state checks for frozen parameters.

Capture ``snapshot = capture_parent_state(module)`` before phase training, then
call ``assert_parent_state(module, snapshot, masks=...)`` after the first
optimizer step and at phase end. Masks map parameter names to boolean/index
selectors identifying the coordinates allowed to change; absent masks mean the
whole parameter must remain identical. This intentionally detects Adam/AdamW
momentum and decoupled weight-decay drift.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn


def _same_bits(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Compare tensor payloads byte-for-byte (including signed zero)."""
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if left.numel() == 0:
        return True
    return torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


def capture_parent_state(module: nn.Module) -> dict[str, torch.Tensor]:
    """Clone every named parameter as the immutable parent-phase reference."""
    return {name: p.detach().clone() for name, p in module.named_parameters()}


def assert_parent_state(
    module: nn.Module,
    parent: Mapping[str, torch.Tensor],
    *,
    masks: Mapping[str, torch.Tensor] | None = None,
    stage: str = "parameter safety check",
) -> None:
    """Raise ``AssertionError`` if any protected parameter coordinates drift.

    ``masks[name]`` is broadcast to the parameter shape and true where updates
    are permitted. All other coordinates are compared bit-for-bit.
    """
    current = dict(module.named_parameters())
    if current.keys() != parent.keys():
        raise AssertionError(f"{stage}: parameter names differ from parent snapshot")
    for name, value in current.items():
        before = parent[name].to(device=value.device)
        allowed = masks.get(name) if masks else None
        protected = torch.ones_like(value, dtype=torch.bool) if allowed is None else ~torch.broadcast_to(allowed.to(value.device, dtype=torch.bool), value.shape)
        if not _same_bits(value.detach()[protected], before[protected]):
            raise AssertionError(f"{stage}: frozen parameter state changed: {name}")
