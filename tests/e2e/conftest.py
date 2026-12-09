"""Shared fixtures, dynamic marker registration, and opaque-box helpers for BHNA E2E tests.

Collection-safety rule: module top-level imports ONLY Python stdlib and pytest.
Third-party packages (`torch`, `numpy`, `yaml`) and `bhna` are imported lazily inside
fixtures and helper functions so `pytest --collect-only` succeeds in any environment.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

E2E_DIR = Path(__file__).resolve().parent
BHNA_ROOT = E2E_DIR.parents[1]
for _p in (str(E2E_DIR), str(BHNA_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from e2e_helpers import (  # noqa: E402, F401
    compute_mse,
    compute_r2,
    extract_state_dict,
    general_end,
    load_strict_json,
    load_yaml_config,
    slice_bounds,
    validate_budget_and_slices,
)


def pytest_configure(config: pytest.Config) -> None:
    """Register E2E tier markers dynamically so --strict-markers produces zero warnings."""
    config.addinivalue_line("markers", "tier1: Tier 1 core functional specification tests")
    config.addinivalue_line("markers", "tier2: Tier 2 boundary, edge-case, and negative tests")
    config.addinivalue_line("markers", "tier3: Tier 3 pairwise cross-feature integration tests")
    config.addinivalue_line("markers", "tier4: Tier 4 end-to-end application workflow tests")


@pytest.fixture(scope="session")
def bhna_root() -> Path:
    return BHNA_ROOT


@pytest.fixture(scope="session")
def config_path(bhna_root: Path) -> Path:
    return bhna_root / "configs" / "bhna_v1.yaml"


@pytest.fixture(scope="session")
def bhna_config(config_path: Path) -> dict[str, Any]:
    return load_yaml_config(config_path)


@pytest.fixture(scope="session")
def checkpoints_dir(bhna_root: Path) -> Path:
    return bhna_root / "checkpoints"


@pytest.fixture(scope="session")
def results_dir(bhna_root: Path) -> Path:
    return bhna_root / "results"


@pytest.fixture(scope="session")
def python_bin() -> str:
    return sys.executable
