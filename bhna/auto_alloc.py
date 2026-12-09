"""Amendment A11: automatic, validation-only width allocation for specialists.

Pure functions only. For each op the grid specialist at each width in
``WIDTH_GRID`` gives a validation FVU (1 - val atomic R^2). ``choose_allocation``
picks one width per op by exhaustive search over the grid^6 combinations,
minimizing the summed FVU subject to a total-width budget. Ties go to the
smaller total width, then to the lexicographically smaller width vector.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

WIDTH_GRID: tuple[int, ...] = (10, 20, 40, 60, 80)
BUDGET: int = 240
N_OPS: int = 6
GENERAL_END: int = 160
PRIVATE_END: int = 400


def grid_private(width: int) -> tuple[int, int]:
    """Return the private substrate slice ``(160, 160 + width)`` for a specialist of ``width`` units."""
    if isinstance(width, bool) or not isinstance(width, int):
        raise ValueError(f"width must be an int, got {width!r}")
    if width < 1 or GENERAL_END + width > PRIVATE_END:
        raise ValueError(f"width must satisfy 1 <= width <= {PRIVATE_END - GENERAL_END}, got {width}")
    return GENERAL_END, GENERAL_END + width


def choose_allocation(
    val_fvu: Mapping[int, Mapping[int, float]],
    grid: Sequence[int] = WIDTH_GRID,
    budget: int = BUDGET,
) -> dict[str, Any]:
    """Choose one width per op minimizing sum of validation FVU under a total-width budget.

    ``val_fvu[op][width]`` must be defined for every op in 0..5 and every width in ``grid``.
    Returns ``{"widths": {op: w}, "objective": float, "total_width": int}``.
    """
    widths = tuple(int(w) for w in grid)
    if not widths or len(set(widths)) != len(widths):
        raise ValueError(f"grid must be a non-empty sequence of distinct widths, got {list(grid)}")
    for w in widths:
        grid_private(w)
    for op in range(N_OPS):
        if op not in val_fvu:
            raise ValueError(f"val_fvu is missing op {op}")
        for w in widths:
            if w not in val_fvu[op]:
                raise ValueError(f"val_fvu is missing op {op} width {w}")
            value = float(val_fvu[op][w])
            if not math.isfinite(value):
                raise ValueError(f"val_fvu[{op}][{w}] must be finite, got {value}")

    best_key: tuple[float, int, tuple[int, ...]] | None = None
    for combo in itertools.product(widths, repeat=N_OPS):
        total = sum(combo)
        if total > budget:
            continue
        objective = 0.0
        for op, w in enumerate(combo):
            objective += float(val_fvu[op][w])
        key = (objective, total, combo)
        if best_key is None or key < best_key:
            best_key = key
    if best_key is None:
        raise ValueError(f"no allocation fits budget {budget} with grid {list(widths)}")

    objective, total, combo = best_key
    return {
        "widths": {op: int(w) for op, w in enumerate(combo)},
        "objective": float(objective),
        "total_width": int(total),
    }
