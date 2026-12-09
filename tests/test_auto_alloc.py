"""Tests for Amendment A11 automatic validation-only width allocation."""
from __future__ import annotations

import importlib.util
import itertools
import json
import random
from pathlib import Path

import pytest
import torch
import yaml

from bhna.admission import AdmissionQueue
from bhna.auto_alloc import BUDGET, WIDTH_GRID, choose_allocation, grid_private
from bhna.io import sha256_file
from bhna.substrate import BHNASubstrate

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "07_auto_alloc.py"
CONFIG_PATH = ROOT / "configs" / "bhna_v1.yaml"


def _load_script():
    spec = importlib.util.spec_from_file_location("auto_alloc_07_test", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


MOD = _load_script()


# ---------------------------------------------------------------------------
# Allocation rule
# ---------------------------------------------------------------------------

def _reference(val, grid, budget):
    """Exhaustive oracle: all feasible combinations, ordered by (objective, total, widths)."""
    feasible = []
    for combo in itertools.product(grid, repeat=6):
        if sum(combo) > budget:
            continue
        objective = sum(float(val[op][w]) for op, w in enumerate(combo))
        feasible.append((objective, sum(combo), combo))
    return min(feasible)


def _random_table(rng: random.Random, *, integer: bool) -> dict[int, dict[int, float]]:
    table: dict[int, dict[int, float]] = {}
    for op in range(6):
        table[op] = {}
        for w in WIDTH_GRID:
            table[op][w] = float(rng.randint(0, 3)) if integer else rng.random()
    return table


def test_grid_private_maps_width_to_slice_from_160():
    assert grid_private(10) == (160, 170)
    assert grid_private(80) == (160, 240)
    assert grid_private(240) == (160, 400)
    for bad in (0, -5, 241, True, 10.0, "20"):
        with pytest.raises(ValueError):
            grid_private(bad)  # type: ignore[arg-type]


def test_grid_and_budget_constants_match_preregistration():
    assert WIDTH_GRID == (10, 20, 40, 60, 80)
    assert BUDGET == 240


@pytest.mark.parametrize("integer", [True, False])
def test_choose_allocation_matches_exhaustive_reference(integer):
    rng = random.Random(7 if integer else 11)
    for trial in range(12):
        val = _random_table(rng, integer=integer)
        budget = BUDGET if trial % 2 == 0 else rng.choice([60, 100, 150, 200])
        got = choose_allocation(val, budget=budget)
        obj, total, combo = _reference(val, WIDTH_GRID, budget)
        assert tuple(got["widths"][op] for op in range(6)) == combo
        assert got["total_width"] == total == sum(combo)
        assert got["objective"] == pytest.approx(obj, abs=1e-12)
        assert got["total_width"] <= budget


def test_budget_is_binding_when_unconstrained_optimum_exceeds_it():
    # FVU strictly decreasing in width: unconstrained optimum is 80 everywhere (480 units).
    val = {op: {w: 1.0 / w for w in WIDTH_GRID} for op in range(6)}
    got = choose_allocation(val)
    assert got["total_width"] <= BUDGET
    assert got["total_width"] == 240
    obj, total, combo = _reference(val, WIDTH_GRID, BUDGET)
    assert tuple(got["widths"][op] for op in range(6)) == combo


def test_tie_break_prefers_smaller_total_then_lexicographic_widths():
    # Every width equally good: total-width tie-break must give all ten.
    val = {op: {w: 0.5 for w in WIDTH_GRID} for op in range(6)}
    got = choose_allocation(val)
    assert got == {"widths": {op: 10 for op in range(6)}, "objective": 3.0, "total_width": 60}


def test_tie_break_on_objective_then_total_not_first_listed_width():
    # Upgrading any single op from 10 to 40 costs nothing in objective but adds 30 units, so
    # the smaller-total allocation must win over the equally good upgrades.
    val = {op: {10: 1.0, 40: 1.0} for op in range(6)}
    got = choose_allocation(val, grid=(10, 40), budget=100)
    assert got == {"widths": {op: 10 for op in range(6)}, "objective": 6.0, "total_width": 60}


def test_lexicographic_tie_break_when_total_and_objective_tie():
    # Budget 70 allows exactly one op at width 20. Every op has FVU 1.0 at width 10 and 0.0 at 20,
    # so the six single upgrades tie on objective (5.0) and total (70). The lexicographically
    # smallest width vector is the one whose 20 sits at the last op: (10, 10, 10, 10, 10, 20).
    val = {op: {10: 1.0, 20: 0.0} for op in range(6)}
    got = choose_allocation(val, grid=(10, 20), budget=70)
    assert got["objective"] == pytest.approx(5.0)
    assert got["total_width"] == 70
    assert [got["widths"][op] for op in range(6)] == [10, 10, 10, 10, 10, 20]


def test_always_feasible_on_default_grid():
    val = {op: {w: 1.0 for w in WIDTH_GRID} for op in range(6)}
    assert choose_allocation(val)["total_width"] == 60


@pytest.mark.parametrize("bad", ["missing_op", "missing_width", "nan"])
def test_choose_allocation_rejects_incomplete_or_nonfinite_tables(bad):
    val = {op: {w: 1.0 for w in WIDTH_GRID} for op in range(6)}
    if bad == "missing_op":
        del val[3]
    elif bad == "missing_width":
        del val[2][40]
    else:
        val[1][20] = float("nan")
    with pytest.raises(ValueError):
        choose_allocation(val)


# ---------------------------------------------------------------------------
# Verdict relabel
# ---------------------------------------------------------------------------

def test_verdict_relabel_maps_a2_labels_to_a11_labels():
    assert MOD.relabel_verdict("Specialization beyond capacity") == "Specialists better"
    assert MOD.relabel_verdict("Capacity explains the A1 gain") == "Equivalent"
    assert MOD.relabel_verdict("Dense better") == "Dense better"
    assert MOD.relabel_verdict("Inconclusive") == "Inconclusive"
    with pytest.raises(ValueError):
        MOD.relabel_verdict("Comparator better")


# ---------------------------------------------------------------------------
# Tiny end-to-end pipeline on random-init substrate fixtures
# ---------------------------------------------------------------------------

def _masks() -> dict[str, torch.Tensor]:
    out = {k: torch.zeros(160, dtype=torch.bool) for k in ("U", "G1", "G2")}
    out["U"][0:64] = True
    out["G1"][64:112] = True
    out["G2"][112:160] = True
    return out


class _FakeContext:
    """Stands in for SeedContext: random-init parent (no pinned legacy artifact) and fixed masks."""

    def __init__(self, seed: int, root: Path) -> None:
        self.seed = seed
        with CONFIG_PATH.open() as handle:
            self._config = yaml.safe_load(handle)
        torch.manual_seed(0)
        self._state = BHNASubstrate(self._config).state_dict()
        self._parent_path = root / f"fake_parent_seed{seed}.pt"
        torch.save({"config": self._config, "model_state_dict": self._state}, self._parent_path)
        mask_path = root / f"fake_mask_seed{seed}.pt"
        torch.save(_masks(), mask_path)
        self._mask_sha = sha256_file(mask_path)

    def parent(self) -> dict:
        return {
            "path": self._parent_path,
            "config": self._config,
            "state_dict": self._state,
            "sha256": sha256_file(self._parent_path),
        }

    def mask(self):
        return _masks(), self._mask_sha


@pytest.fixture
def tiny_env(tmp_path, monkeypatch):
    monkeypatch.setattr(MOD, "SeedContext", lambda seed: _FakeContext(seed, tmp_path))
    queue = AdmissionQueue(tmp_path / "q", max_jobs=1, threads_per_job=1)
    return {
        "ck": tmp_path / "ck",
        "out": tmp_path / "out",
        "queue": queue,
        "tmp": tmp_path,
    }


def _run_all_cells(env, seed: int, tiny: bool = True) -> list[str]:
    statuses = []
    for op in range(6):
        for width in WIDTH_GRID:
            statuses.append(
                MOD.run_grid_cell(
                    seed=seed, op=op, width=width, device="cpu", checkpoint_dir=env["ck"], out=env["out"],
                    tiny=tiny, queue=env["queue"], owner="test",
                )
            )
    return statuses


def test_tiny_grid_select_and_skip_rerun(tiny_env):
    env = tiny_env
    statuses = _run_all_cells(env, seed=0)
    assert statuses == ["trained"] * 30
    records = sorted(env["out"].glob("seed0_op*_w*.json"))
    assert len(records) == 30
    checkpoints = sorted((env["ck"] / "seed0").glob("op*_w*.pt"))
    assert len(checkpoints) == 30
    jobs = [json.loads(p.read_text()) for p in sorted((env["tmp"] / "q" / "jobs").glob("*/status.json"))]
    assert len(jobs) == 30 and all(j["status"] == "succeeded" for j in jobs)

    rec = json.loads((env["out"] / "seed0_op0_w10.json").read_text())
    assert rec["val_fvu"] == pytest.approx(1.0 - rec["val_atomic_r2"])
    assert rec["checkpoint_sha256"] == sha256_file(env["ck"] / "seed0" / "op0_w10.pt")
    assert rec["epoch"] == 2 and rec["private"] == [160, 170] and rec["tiny"] is True

    # Re-running skips every completed cell and launches no new queue jobs.
    assert _run_all_cells(env, seed=0) == ["skipped"] * 30
    jobs_after = list((env["tmp"] / "q" / "jobs").glob("*/status.json"))
    assert len(jobs_after) == 30

    payload = MOD.select_seed(0, checkpoint_dir=env["ck"], out=env["out"], device_tag="cpu", tiny=True, sha="test")
    assert set(payload["allocation"]) == {str(op) for op in range(6)}
    assert payload["total_width"] == sum(payload["allocation"].values()) <= 240
    assert all(w in WIDTH_GRID for w in payload["allocation"].values())
    assert set(payload["depths"]) == {"2", "3", "4", "6", "8"}
    assert set(payload["atomic"]) == {str(op) for op in range(6)}
    for op in range(6):
        assert payload["atomic"][str(op)]["width"] == payload["allocation"][str(op)]
        assert payload["atomic"][str(op)]["eval_atomic_r2"] == pytest.approx(
            payload["atomic"][str(op)]["train_eval_atomic_r2"], abs=1e-3
        )
    # The selected widths are the validation argmin under the rule.
    val = {op: {w: json.loads((env["out"] / f"seed0_op{op}_w{w}.json").read_text())["val_fvu"]
                for w in WIDTH_GRID} for op in range(6)}
    assert payload["allocation"] == {str(k): v for k, v in choose_allocation(val)["widths"].items()}


def test_failed_cell_marks_queue_job_failed(tiny_env, monkeypatch):
    env = tiny_env

    def boom(**_kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(MOD, "train_cell", boom)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        MOD.run_grid_cell(
            seed=0, op=0, width=10, device="cpu", checkpoint_dir=env["ck"], out=env["out"],
            tiny=True, queue=env["queue"], owner="test",
        )
    jobs = [json.loads(p.read_text()) for p in (env["tmp"] / "q" / "jobs").glob("*/status.json")]
    assert len(jobs) == 1 and jobs[0]["status"] == "failed"
    assert "synthetic failure" in jobs[0]["detail"]
    assert not (env["out"] / "seed0_op0_w10.json").exists()


def _synthetic_payload(seed: int, shift: float, allocation: dict[int, int]) -> dict:
    depths = {str(d): {"log10_fvu": -3.0 + shift + 0.01 * seed * d} for d in (2, 3, 4, 6, 8)}
    return {
        "seed": seed,
        "allocation": {str(op): w for op, w in allocation.items()},
        "objective": 1.0,
        "total_width": sum(allocation.values()),
        "depths": depths,
        "slope": 0.05 + 0.01 * seed,
    }


def test_summary_contrasts_verdicts_and_width_counts(tmp_path, monkeypatch):
    seeds = [0, 1, 2]
    alloc = {0: 10, 1: 20, 2: 40, 3: 60, 4: 80, 5: 10}
    payloads = {s: _synthetic_payload(s, shift=0.0, allocation=alloc) for s in seeds}
    comp_dir = tmp_path / "comp"
    comp_dir.mkdir()

    def fake_paths(seed):
        out = {}
        for name, offset in (("dense_joint", 0.5), ("spec_alloc", 0.2), ("moe_top1", 0.9)):
            path = comp_dir / f"{name}_seed{seed}.json"
            path.write_text(json.dumps({"depths": {str(d): {"log10_fvu": -3.0 + offset} for d in (2, 3, 4, 6, 8)}}))
            out[name] = path
        return out

    monkeypatch.setattr(MOD, "comparator_paths", fake_paths)
    summary = MOD.build_summary(payloads, sha="test", tiny=True)

    primary = summary["paired"]["spec_auto_minus_dense_joint"]
    assert primary["comparator"] == "dense_joint"
    assert set(primary["per_depth"]) == {"2", "3", "4", "6", "8"}
    # spec is 0.5 log10 below dense in every seed: strongly "Specialists better".
    for d in ("2", "8"):
        assert primary["verdicts"][d]["label"] == "Specialists better"
        assert primary["verdicts"][d]["raw"] == "Specialization beyond capacity"
    assert "verdicts" not in summary["paired"]["spec_auto_minus_spec_alloc"]
    # spec log10 FVU at depth 2 is -3 + 0.02*s/... (seed term 0.01*s*2); moe fixed at -2.1.
    # Mean over seeds 0,1,2 of (-3 + 0.02*s) - (-2.1) = -0.9 + 0.02.
    assert summary["paired"]["spec_auto_minus_moe_top1"]["per_depth"]["2"]["mean"] == pytest.approx(-0.88, abs=1e-9)
    assert summary["paired"]["spec_auto_minus_dense_joint"]["per_depth"]["2"]["mean"] == pytest.approx(-0.48, abs=1e-9)
    assert summary["width_counts"]["0"]["10"] == 3
    assert summary["width_counts"]["4"]["80"] == 3
    assert summary["allocations"]["1"]["total_width"] == sum(alloc.values())


def test_summary_verdict_absent_for_single_seed(tmp_path, monkeypatch):
    payloads = {0: _synthetic_payload(0, 0.0, {op: 10 for op in range(6)})}

    def fake_paths(seed):
        path = tmp_path / f"c{seed}.json"
        path.write_text(json.dumps({"depths": {str(d): {"log10_fvu": -3.0} for d in (2, 3, 4, 6, 8)}}))
        return {"dense_joint": path, "spec_alloc": path, "moe_top1": path}

    monkeypatch.setattr(MOD, "comparator_paths", fake_paths)
    summary = MOD.build_summary(payloads, sha="test", tiny=True)
    verdict = summary["paired"]["spec_auto_minus_dense_joint"]["verdicts"]["2"]
    assert verdict["label"] is None
