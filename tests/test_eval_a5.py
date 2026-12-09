"""Tests for scripts/03f_eval_a5.py using synthetic fixtures in tmp_path."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from bhna.chain_eval import DEPTHS

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_03F = REPO_ROOT / "scripts" / "03f_eval_a5.py"


@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location("eval_a5_03f", SCRIPT_03F)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_a5_03f"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_seed_fixture(
    base: Path,
    seed: int,
    *,
    epoch: int = 40,
    val_r2: list[float],
    depths_log10: dict[int, float],
) -> None:
    base.mkdir(parents=True, exist_ok=True)
    (base / f"seed{seed}.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "selected_epoch": epoch,
                "depths": {str(d): {"log10_fvu": float(depths_log10[d])} for d in DEPTHS},
            }
        ),
        encoding="utf-8",
    )
    (base / f"seed{seed}_ep{epoch}.json").write_text(
        json.dumps({"seed": seed, "epoch": epoch, "val_atomic_r2": val_r2}),
        encoding="utf-8",
    )


def test_choose_dense_best_and_tie(cli):
    assert cli.choose_dense_best(0.01, 0.005) == "dense_reweighted"
    assert cli.choose_dense_best(0.005, 0.01) == "dense_joint"
    assert cli.choose_dense_best(0.01, 0.01) == "dense_joint"


def test_relabel_a2_verdict(cli):
    assert cli.relabel_a2_verdict("Specialization beyond capacity") == "Specialists better"
    assert cli.relabel_a2_verdict("Capacity explains the A1 gain") == "Equivalent"
    assert cli.relabel_a2_verdict("Dense better") == "Dense better"
    assert cli.relabel_a2_verdict("Inconclusive") == "Inconclusive"
    with pytest.raises(ValueError):
        cli.relabel_a2_verdict("Unknown")


def test_evaluate_a5_end_to_end(tmp_path: Path, cli):
    a2_dir = tmp_path / "a2"
    a5_dir = tmp_path / "a5"
    a4_dir = tmp_path / "a4"
    out_dir = tmp_path / "out"
    a4_dir.mkdir(parents=True, exist_ok=True)

    seeds = [0, 1, 2, 3, 4]
    for s in seeds:
        # Seed 0: tie -> dense_joint; Seed 1: a2 better -> dense_joint; Seeds 2-4: a5 better -> dense_reweighted
        a2_r2 = [0.99] * 6
        if s == 0:
            a5_r2 = [0.99] * 6
        elif s == 1:
            a5_r2 = [0.98] * 6
        else:
            a5_r2 = [0.995] * 6

        a2_depths = {d: -2.0 + 0.01 * s for d in DEPTHS}
        a5_depths = {d: -2.2 + 0.01 * s for d in DEPTHS}
        # spec_alloc: at depth 2, -0.3 better than dense_best; at depth 8, +0.4 worse than dense_best
        a4_depths = {
            d: ((-2.0 + 0.01 * s if s in (0, 1) else -2.2 + 0.01 * s) + (-0.3 if d == 2 else 0.4) + 0.002 * s)
            for d in DEPTHS
        }

        _write_seed_fixture(a2_dir, s, val_r2=a2_r2, depths_log10=a2_depths)
        _write_seed_fixture(a5_dir, s, val_r2=a5_r2, depths_log10=a5_depths)
        (a4_dir / f"seed{s}.json").write_text(
            json.dumps(
                {
                    "seed": s,
                    "depths": {str(d): {"log10_fvu": float(a4_depths[d])} for d in DEPTHS},
                }
            ),
            encoding="utf-8",
        )

    rc = cli.main(
        [
            "--seeds", "0", "1", "2", "3", "4",
            "--a2-dir", str(a2_dir),
            "--a5-dir", str(a5_dir),
            "--a4-dir", str(a4_dir),
            "--out", str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["per_seed"]["0"]["chosen_variant"] == "dense_joint"
    assert summary["per_seed"]["1"]["chosen_variant"] == "dense_joint"
    for s in ("2", "3", "4"):
        assert summary["per_seed"][s]["chosen_variant"] == "dense_reweighted"

    assert summary["verdict"]["2"]["verdict"] == "Specialists better"
    assert summary["verdict"]["8"]["verdict"] == "Dense better"
    assert set(summary["paired"]["spec_alloc_minus_dense_best"]) == {str(d) for d in DEPTHS}
    assert set(summary["paired"]["spec_alloc_minus_dense_reweighted"]) == {str(d) for d in DEPTHS}
    assert summary["paired"]["spec_alloc_minus_dense_best"]["2"]["mean"] == pytest.approx(-0.296, abs=1e-6)
