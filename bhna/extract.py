"""Deterministic neuron partitioning for E1."""
from __future__ import annotations

import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans


def partition_masks(profiles: torch.Tensor, method: str, seed: int) -> dict[str, torch.Tensor]:
    """Partition 160 neurons into universal (64) and two domain groups (48 each).

    Profiles contain six operation response means per neuron, averaged across layers.
    """
    if not isinstance(profiles, torch.Tensor) or profiles.shape != (160, 6):
        raise ValueError("profiles must be a tensor with shape [160, 6]")
    if not profiles.is_floating_point() or not torch.isfinite(profiles).all():
        raise ValueError("profiles must contain finite floating point values")
    if method not in {"activation", "whitened", "random"}:
        raise ValueError("method must be activation, whitened, or random")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    x = profiles.detach().to(device="cpu", dtype=torch.float64).numpy()
    if method == "activation":
        universal = sorted(range(160), key=lambda i: (-x[i].min(), i))[:64]
        rest = [i for i in range(160) if i not in set(universal)]
        rest.sort(key=lambda i: (-(x[i, :3].mean() - x[i, 3:].mean()), i))
        groups = {"U": universal, "G1": rest[:48], "G2": rest[48:]}
    elif method == "random":
        order = torch.randperm(160, generator=torch.Generator().manual_seed(seed)).tolist()
        groups = {"U": order[:64], "G1": order[64:112], "G2": order[112:]}
    else:
        import numpy as np

        mean = x.mean(axis=0)
        centered = x - mean
        covariance = centered.T @ centered / len(x)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        floor = max(float(eigenvalues.max()) * 1e-10, 1e-12)
        whitening = eigenvectors @ np.diag(1.0 / np.sqrt(np.maximum(eigenvalues, floor))) @ eigenvectors.T
        z = centered @ whitening
        model = KMeans(n_clusters=3, random_state=seed, n_init=10).fit(z)
        centers = model.cluster_centers_
        raw_centers = centers @ np.linalg.inv(whitening) + mean
        u = max(range(3), key=lambda j: (raw_centers[j].min(), -j))
        others = sorted((j for j in range(3) if j != u), key=lambda j: (-(raw_centers[j,:3].mean()-raw_centers[j,3:].mean()), j))
        labels = [u, *others]
        slots = [labels.index(j) for j in range(3) for _ in range((64,48,48)[labels.index(j)])]
        cost = ((z[:, None, :] - centers[None, labels, :]) ** 2).sum(axis=2)
        rows, cols = linear_sum_assignment(cost[:, slots])
        assigned = [slots[c] for c in cols]
        groups = {name: [int(rows[k]) for k, g in enumerate(assigned) if g == gi] for gi, name in enumerate(("U", "G1", "G2"))}
    masks = {name: torch.zeros(160, dtype=torch.bool) for name in ("U", "G1", "G2")}
    for name, indices in groups.items(): masks[name][indices] = True
    return masks
