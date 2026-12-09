"""Tests for scripts/04_replication.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_04 = ROOT / "scripts" / "04_replication.py"
DEPTHS = (2, 3, 4, 6, 8)


def _load_mod():
    spec = importlib.util.spec_from_file_location("replication_04_test", SCRIPT_04)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_chain(path: Path, val_by_depth: dict[int, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "depths": {str(d): {"log10_fvu": float(val_by_depth[d])} for d in DEPTHS},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_fixtures(
    tmp_path: Path,
    *,
    seeds: list[int],
    spec_val: float,
    dense_val: float,
    moe_val: float,
    include_phase1: bool = False,
) -> dict[str, Path]:
    spec_dir = tmp_path / "rep" / "a4_eval"
    dense_dir = tmp_path / "rep" / "a2_dense"
    moe_dir = tmp_path / "rep" / "a6_routing"
    phase1_dir = tmp_path / "rep" / "phase1"
    for i, s in enumerate(seeds):
        jitter = 0.01 * i
        _write_chain(spec_dir / f"seed{s}.json", {d: spec_val + jitter for d in DEPTHS})
        _write_chain(dense_dir / f"seed{s}.json", {d: dense_val + 0.5 * jitter for d in DEPTHS})
        _write_chain(moe_dir / f"seed{s}_moe_top1.json", {d: moe_val + 0.5 * jitter for d in DEPTHS})
        if include_phase1:
            phase1_dir.mkdir(parents=True, exist_ok=True)
            (phase1_dir / f"phase1_general_seed{s}.json").write_text(
                json.dumps({"atomic_r2": 0.999, "familiar_r2": 0.995, "heldout_r2": 0.991, "all_gates_passed": True}),
                encoding="utf-8",
            )
    return {
        "spec_dir": spec_dir,
        "dense_dir": dense_dir,
        "moe_dir": moe_dir,
        "phase1_dir": phase1_dir,
    }


def test_replication_replicated_true(tmp_path: Path):
    mod = _load_mod()
    seeds = [5, 6, 7, 8, 9]
    dirs = _make_fixtures(tmp_path, seeds=seeds, spec_val=-3.3, dense_val=-2.7, moe_val=-2.4, include_phase1=True)
    out = tmp_path / "rep" / "summary.json"
    rc = mod.main([
        "--seeds", *[str(s) for s in seeds],
        "--spec-dir", str(dirs["spec_dir"]),
        "--dense-dir", str(dirs["dense_dir"]),
        "--moe-dir", str(dirs["moe_dir"]),
        "--phase1-dir", str(dirs["phase1_dir"]),
        "--out", str(out),
        "--pooled-seeds", *[str(s) for s in seeds],
    ])
    assert rc == 0
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["primary"]["replicated"] is True
    assert summary["primary"]["verdicts"]["spec_alloc_minus_dense_joint"]["2"] == "Specialists better"
    assert summary["primary"]["verdicts"]["spec_alloc_minus_moe_top1"]["8"] == "Specialists better"
    assert summary["secondary"]["label"] == "not confirmatory"
    assert summary["secondary"]["phase1_gates"]["5"]["all_gates_passed"] is True


def test_replication_not_replicated(tmp_path: Path):
    mod = _load_mod()
    seeds = [5, 6, 7, 8, 9]
    # spec == dense -> Equivalent, so not replicated
    dirs = _make_fixtures(tmp_path, seeds=seeds, spec_val=-3.0, dense_val=-3.0, moe_val=-2.4)
    summary = mod.build_replication_summary(
        seeds=seeds,
        spec_dir=dirs["spec_dir"],
        dense_dir=dirs["dense_dir"],
        moe_dir=dirs["moe_dir"],
        phase1_dir=dirs["phase1_dir"],
        pooled_seeds=seeds,
        spec_dir_0=dirs["spec_dir"],
        dense_dir_0=dirs["dense_dir"],
        moe_dir_0=dirs["moe_dir"],
    )
    assert summary["primary"]["replicated"] is False
    assert summary["primary"]["verdicts"]["spec_alloc_minus_dense_joint"]["2"] == "Equivalent"


def test_replication_missing_file_raises(tmp_path: Path):
    mod = _load_mod()
    seeds = [5, 6, 7, 8, 9]
    dirs = _make_fixtures(tmp_path, seeds=[5, 6, 7, 8], spec_val=-3.3, dense_val=-2.7, moe_val=-2.4)
    with pytest.raises(FileNotFoundError):
        mod.build_replication_summary(
            seeds=seeds,
            spec_dir=dirs["spec_dir"],
            dense_dir=dirs["dense_dir"],
            moe_dir=dirs["moe_dir"],
            phase1_dir=dirs["phase1_dir"],
            pooled_seeds=seeds,
            spec_dir_0=dirs["spec_dir"],
            dense_dir_0=dirs["dense_dir"],
            moe_dir_0=dirs["moe_dir"],
        )
