"""Frozen latent anchors used to expose stable specialist interfaces."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class CanonicalInterfaceAnchor(nn.Module):
    """Seeded orthogonal projection followed by fixed unit-affine LayerNorm."""

    def __init__(self, dim: int = 64, seed: int = 0, eps: float = 1e-5):
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        q, r = torch.linalg.qr(torch.randn(dim, dim, generator=gen))
        signs = torch.sign(torch.diag(r)); signs[signs == 0] = 1
        q = q * signs.unsqueeze(0)
        self.register_buffer("Q", q)
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=True)
        with torch.no_grad():
            self.norm.weight.fill_(1)
            self.norm.bias.zero_()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.norm(F.linear(latent, self.Q))


class RelativeRepresentations(nn.Module):
    """Cosine similarities to a fixed, persisted set of reference latents."""

    def __init__(self, references: torch.Tensor):
        super().__init__()
        if references.ndim != 2 or references.shape[0] == 0:
            raise ValueError("references must be a nonempty [n, dim] tensor")
        self.register_buffer("references", F.normalize(references.detach().clone(), dim=-1))

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.shape[-1] != self.references.shape[-1]:
            raise ValueError("latent dimension must match references")
        return F.normalize(latent, dim=-1) @ self.references.T

    @classmethod
    def from_seed(cls, dim: int = 64, count: int = 64, seed: int = 0) -> "RelativeRepresentations":
        if dim <= 0 or count <= 0:
            raise ValueError("dim and count must be positive")
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        return cls(torch.randn(count, dim, generator=gen))
