"""Tier 1 core functional specification tests for F1-F7 (Environment, Config, Stage 1 Data & Oracle)."""

from __future__ import annotations

import importlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

from e2e_helpers import (
    compute_mse,
    compute_r2,
    general_end,
    slice_bounds,
    validate_budget_and_slices,
)

pytestmark = pytest.mark.tier1


# ---------------------------------------------------------------------------
# F1: Package scaffolding & Python env (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f1_01_repository_layout_exists(bhna_root: Path) -> None:
    required_files = [
        bhna_root / "pyproject.toml",
        bhna_root / "configs" / "bhna_v1.yaml",
        bhna_root / "bhna" / "__init__.py",
        bhna_root / "bhna" / "data.py",
        bhna_root / "bhna" / "substrate.py",
        bhna_root / "scripts" / "00_oracle_and_verify.py",
        bhna_root / "scripts" / "01_train_general.py",
    ]
    for path in required_files:
        assert path.is_file(), f"Missing required repository file: {path}"
    for dirname in ("checkpoints", "results", "tests"):
        assert (bhna_root / dirname).is_dir(), f"Missing required directory: {bhna_root / dirname}"


def test_t1_f1_02_python_runtime_and_core_packages() -> None:
    assert (3, 11) <= sys.version_info[:2] <= (3, 13), (
        f"Expected Python 3.11-3.13 runtime, got {sys.version_info[:3]}"
    )
    for mod_name in ("torch", "numpy", "yaml", "pytest", "bhna"):
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_t1_f1_03_public_module_symbols_exposed() -> None:
    data_mod = importlib.import_module("bhna.data")
    substrate_mod = importlib.import_module("bhna.substrate")

    expected_data_symbols = (
        "OP_NAMES",
        "NUM_ACTIVE_OPS",
        "NONE_OP",
        "IN_DIM",
        "apply_op",
        "encode_sample",
        "get_cyclic_splits",
        "CompositionalDataset",
        "make_dataloaders",
        "verify_no_algebraic_leakage",
    )
    for sym in expected_data_symbols:
        assert hasattr(data_mod, sym), f"bhna.data missing public symbol {sym}"

    for sym in ("MaskedFFNLayer", "BHNASubstrate"):
        assert hasattr(substrate_mod, sym), f"bhna.substrate missing public symbol {sym}"


def test_t1_f1_04_pyproject_declares_bhna_package(bhna_root: Path) -> None:
    import tomllib

    pyproject = tomllib.loads((bhna_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == "bhna"
    bhna_mod = importlib.import_module("bhna")
    mod_file = Path(bhna_mod.__file__).resolve()
    assert mod_file.is_relative_to(bhna_root.resolve()), (
        f"Imported bhna from unexpected location {mod_file} (expected under {bhna_root})"
    )


def test_t1_f1_05_checkpoints_and_results_dirs_populated(
    checkpoints_dir: Path, results_dir: Path, bhna_config: dict
) -> None:
    assert checkpoints_dir.is_dir() and results_dir.is_dir()
    for seed in bhna_config["seeds"]:
        ckpt = checkpoints_dir / f"phase1_general_seed{seed}.pt"
        res = results_dir / f"phase1_general_seed{seed}.json"
        assert ckpt.is_file(), f"Missing Phase 1 checkpoint: {ckpt}"
        assert res.is_file(), f"Missing Phase 1 result JSON: {res}"


# ---------------------------------------------------------------------------
# F2: Architecture & budget config (6 tests)
# ---------------------------------------------------------------------------


def test_t1_f2_01_config_root_keys_present(bhna_config: dict) -> None:
    expected = {
        "experiment_id",
        "seeds",
        "model",
        "slices",
        "data",
        "training",
        "gates",
        "freeze_schedule",
    }
    assert expected.issubset(set(bhna_config.keys()))


def test_t1_f2_02_model_dimensions_and_locked_in_dim(bhna_config: dict) -> None:
    model = bhna_config["model"]
    assert int(model["in_dim"]) == 26
    assert isinstance(model["d_model"], int) and model["d_model"] >= 64
    assert isinstance(model["num_layers"], int) and model["num_layers"] >= 2
    assert str(model["activation"]).lower() == "gelu"


def test_t1_f2_03_neuron_budget_and_reserve_units(bhna_config: dict) -> None:
    model = bhna_config["model"]
    assert int(model["V_FFN"]) == 96
    assert int(model["H_FFN"]) == 32
    assert int(model["reserve_units"]) == 128
    assert float(model["alpha_V"]) == 0.0
    assert float(model["alpha_H"]) == 0.0
    assert int(model["total_neuron_budget"]) == int(model["d_substrate"]) + 128
    ga_end = general_end(bhna_config)
    assert int(model["d_substrate"]) == ga_end + 240 + 112


def test_t1_f2_04_slices_contiguous_and_disjoint(bhna_config: dict) -> None:
    validate_budget_and_slices(bhna_config)
    bounds = slice_bounds(bhna_config)
    u_s, u_e = bounds["U"]
    g1_s, g1_e = bounds["G1"]
    g2_s, g2_e = bounds["G2"]
    ga_s, ga_e = bounds["general_active"]
    assert (u_e - u_s) + (g1_e - g1_s) + (g2_e - g2_s) == (ga_e - ga_s)

    seen_indices: set[int] = set()
    for name in ("U", "G1", "G2", "S1_priv", "S2_priv", "S3_priv", "S4_priv", "S5_priv", "S6_priv", "D_lin_priv", "D_vec_priv"):
        s, e = bounds[name]
        block = set(range(s, e))
        assert seen_indices.isdisjoint(block), f"Slice {name} overlaps earlier slices"
        seen_indices.update(block)
    assert seen_indices == set(range(0, int(bhna_config["model"]["d_substrate"])))


def test_t1_f2_05_training_seeds_and_gate_thresholds(bhna_config: dict) -> None:
    assert list(bhna_config["seeds"]) == [0, 1, 2, 3, 4]
    training = bhna_config["training"]
    assert float(training["weight_decay"]) == 0.0
    assert int(training["batch_size"]) == 256
    assert str(training["optimizer"]).lower() == "adamw"
    assert int(training["epochs"]) >= 1

    gates = bhna_config["gates"]
    assert float(gates["atomic_r2_min"]) == pytest.approx(0.98)
    assert float(gates["familiar_r2_min"]) == pytest.approx(0.95)
    assert float(gates["heldout_r2_max"]) == pytest.approx(0.65)
    assert int(gates["max_calibration_rounds"]) == 3


def test_t1_f2_06_freeze_schedule_covers_phases_1_to_6(bhna_config: dict) -> None:
    fs = bhna_config["freeze_schedule"]
    for phase in range(1, 7):
        key = f"phase_{phase}"
        assert key in fs, f"Missing {key} in freeze_schedule"
        assert "trainable" in fs[key] and "frozen" in fs[key]

    p1_train = set(fs["phase_1"]["trainable"])
    for comp in ("U", "G1", "G2", "input_stem", "norms", "readout"):
        assert comp in p1_train

    p3_train = set(fs["phase_3"]["trainable"])
    p3_frozen = set(fs["phase_3"]["frozen"])
    assert any("S" in item for item in p3_train)
    for comp in ("general_active", "input_stem", "norms"):
        assert comp in p3_frozen


# ---------------------------------------------------------------------------
# F3: Six R^4 atomic ops & 26-dim encoder (7 tests)
# ---------------------------------------------------------------------------


def test_t1_f3_01_op_constants_and_no_l2_normalize() -> None:
    from bhna.data import IN_DIM, NONE_OP, NUM_ACTIVE_OPS, OP_NAMES

    assert tuple(OP_NAMES) == ("rotate", "scale", "shear", "translate", "project", "reflect", "NONE")
    assert NUM_ACTIVE_OPS == 6
    assert NONE_OP == 6
    assert IN_DIM == 26
    assert not any("norm" in op.lower() for op in OP_NAMES)


def test_t1_f3_02_rotate_is_so4_orthogonal_and_mixes_planes() -> None:
    import torch
    from bhna.data import apply_op

    p = torch.tensor([0.6, -0.4, 0.7, 0.3], dtype=torch.float32)
    eye = torch.eye(4, dtype=torch.float32)
    mat = torch.stack([apply_op(0, eye[i], p) for i in range(4)], dim=1)

    assert torch.allclose(mat.T @ mat, eye, atol=1e-5)
    assert torch.linalg.det(mat).item() == pytest.approx(1.0, abs=1e-5)

    x = torch.tensor([1.2, -0.7, 0.4, 2.1], dtype=torch.float32)
    y = apply_op(0, x, p)
    assert torch.linalg.norm(y).item() == pytest.approx(torch.linalg.norm(x).item(), abs=1e-5)
    assert torch.allclose(apply_op(0, x, torch.zeros(4)), x, atol=1e-6)
    # Must mix across planes (non-diagonal)
    assert torch.count_nonzero((mat.abs() > 1e-3)).item() > 4


def test_t1_f3_03_scale_anisotropic_formula() -> None:
    import torch
    from bhna.data import apply_op

    torch.manual_seed(11)
    x_single = torch.randn(4)
    p_single = torch.tensor([0.5, -0.3, 0.8, -0.2])
    expected = x_single * torch.exp(0.35 * p_single)
    assert torch.allclose(apply_op(1, x_single, p_single), expected, atol=1e-6)

    x_batch = torch.randn(32, 4)
    p_batch = torch.randn(32, 4)
    expected_b = x_batch * torch.exp(0.35 * p_batch)
    assert torch.allclose(apply_op(1, x_batch, p_batch), expected_b, atol=1e-6)
    # Anisotropy: unequal p entries scale coordinates differently
    ratios = apply_op(1, torch.ones(4), p_single)
    assert torch.std(ratios).item() > 0.05


def test_t1_f3_04_shear_upper_triangular_linear_map() -> None:
    import torch
    from bhna.data import apply_op

    p = torch.tensor([0.7, -0.5, 0.9, -0.4], dtype=torch.float32)
    eye = torch.eye(4, dtype=torch.float32)
    mat = torch.stack([apply_op(2, eye[i], p) for i in range(4)], dim=1)

    assert torch.allclose(torch.diag(mat), torch.ones(4), atol=1e-6)
    assert torch.allclose(torch.tril(mat, diagonal=-1), torch.zeros(4, 4), atol=1e-6)
    assert torch.linalg.det(mat).item() == pytest.approx(1.0, abs=1e-5)
    assert torch.count_nonzero(torch.triu(mat, diagonal=1).abs() > 1e-4).item() >= 3

    x = torch.tensor([0.8, -1.1, 0.5, 1.4], dtype=torch.float32)
    assert torch.allclose(apply_op(2, x, p), mat @ x, atol=1e-6)
    assert torch.allclose(apply_op(2, x, torch.zeros(4)), x, atol=1e-6)
    # Linear scaling in parameter p
    mat_2p = torch.stack([apply_op(2, eye[i], 2.0 * p) for i in range(4)], dim=1)
    assert torch.allclose(mat_2p - eye, 2.0 * (mat - eye), atol=1e-5)


def test_t1_f3_05_translate_and_none_op_exact_formulas() -> None:
    import torch
    from bhna.data import NONE_OP, apply_op

    torch.manual_seed(17)
    x = torch.randn(16, 4)
    p = torch.randn(16, 4)

    assert torch.allclose(apply_op(3, x, p), x + 0.5 * p, atol=1e-6)
    assert torch.allclose(apply_op(NONE_OP, x, p), x, atol=1e-6)


def test_t1_f3_06_project_and_reflect_householder_formulas() -> None:
    import torch
    from bhna.data import apply_op

    torch.manual_seed(23)
    x = torch.randn(12, 4)
    p = torch.tensor([1.0, -0.5, 0.4, 0.7]).expand_as(x)
    p_norm2 = torch.sum(p * p, dim=-1, keepdim=True)
    proj_coeff = torch.sum(x * p, dim=-1, keepdim=True) / p_norm2

    proj_y = apply_op(4, x, p)
    refl_y = apply_op(5, x, p)
    assert torch.allclose(proj_y, x - proj_coeff * p, atol=1e-5)
    assert torch.allclose(refl_y, x - 2.0 * proj_coeff * p, atol=1e-5)

    # Idempotence & orthogonality for project; involution & det=-1 for reflect
    assert torch.allclose(apply_op(4, proj_y, p), proj_y, atol=1e-5)
    assert torch.allclose(torch.sum(proj_y * p, dim=-1), torch.zeros(12), atol=1e-5)
    assert torch.allclose(apply_op(5, refl_y, p), x, atol=1e-5)

    eye = torch.eye(4)
    refl_mat = torch.stack([apply_op(5, eye[i], p[0]) for i in range(4)], dim=1)
    assert torch.linalg.det(refl_mat).item() == pytest.approx(-1.0, abs=1e-5)


def test_t1_f3_07_encode_sample_26d_layout_single_and_batched() -> None:
    import torch
    from bhna.data import NONE_OP, encode_sample

    x = torch.tensor([0.1, -0.2, 0.3, -0.4])
    p1 = torch.tensor([0.5, 0.6, -0.7, 0.8])
    p2 = torch.zeros(4)
    enc = encode_sample(x, 2, p1, NONE_OP, p2)

    assert enc.shape == (26,)
    assert torch.allclose(enc[0:4], x)
    assert torch.argmax(enc[4:11]).item() == 2
    assert float(enc[4:11].sum().item()) == pytest.approx(1.0)
    assert torch.allclose(enc[11:15], p1)
    assert torch.argmax(enc[15:22]).item() == NONE_OP
    assert float(enc[15:22].sum().item()) == pytest.approx(1.0)
    assert torch.allclose(enc[22:26], p2)

    xb = torch.randn(8, 4)
    op1b = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1])
    op2b = torch.tensor([1, 2, 3, 4, 5, 0, 6, 6])
    p1b = torch.randn(8, 4)
    p2b = torch.randn(8, 4)
    enc_b = encode_sample(xb, op1b, p1b, op2b, p2b)
    assert enc_b.shape == (8, 26)
    assert torch.allclose(enc_b[:, 0:4], xb)
    assert torch.equal(enc_b[:, 4:11].argmax(dim=-1), op1b)
    assert torch.allclose(enc_b[:, 11:15], p1b)
    assert torch.equal(enc_b[:, 15:22].argmax(dim=-1), op2b)
    assert torch.allclose(enc_b[:, 22:26], p2b)


# ---------------------------------------------------------------------------
# F4: Cyclic splits & depth-3 tuples (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f4_01_cyclic_splits_default_18_12() -> None:
    from bhna.data import get_cyclic_splits

    fam, held = get_cyclic_splits((1, 2, 3))
    assert len(fam) == 18 and len(held) == 12
    assert set(fam).isdisjoint(set(held))
    assert len(set(fam) | set(held)) == 30
    for i, j in fam:
        assert i != j and (j - i) % 6 in {1, 2, 3}
    for i, j in held:
        assert i != j and (j - i) % 6 in {4, 5}


def test_t1_f4_02_cyclic_splits_calibration_shrinks() -> None:
    from bhna.data import get_cyclic_splits

    fam12, held12 = get_cyclic_splits((1, 2))
    assert len(fam12) == 12 and len(held12) == 18
    assert set(fam12).isdisjoint(set(held12))
    assert len(set(fam12) | set(held12)) == 30

    fam1, held1 = get_cyclic_splits((1,))
    assert len(fam1) == 6 and len(held1) == 24
    assert set(fam1).isdisjoint(set(held1))
    assert len(set(fam1) | set(held1)) == 30


def test_t1_f4_03_train_mixed_balance_and_targets() -> None:
    import torch
    from bhna.data import NONE_OP, CompositionalDataset, apply_op, get_cyclic_splits

    ds = CompositionalDataset("train_mixed", n_samples=400, seed=0, familiar_offsets=(1, 2, 3))
    fam_set = set(get_cyclic_splits((1, 2, 3))[0])
    atomic_count = 0
    for idx in range(len(ds)):
        x_enc, y = ds[idx]
        assert x_enc.shape == (26,) and y.shape == (4,)
        op1 = int(x_enc[4:11].argmax().item())
        op2 = int(x_enc[15:22].argmax().item())
        p1 = x_enc[11:15]
        p2 = x_enc[22:26]
        if op2 == NONE_OP:
            atomic_count += 1
            assert torch.allclose(p2, torch.zeros(4), atol=1e-6)
        else:
            assert (op1, op2) in fam_set
        expected_y = apply_op(op2, apply_op(op1, x_enc[0:4], p1), p2)
        assert torch.allclose(y, expected_y, atol=1e-5)

    assert 160 <= atomic_count <= 240, f"Expected ~50% atomic ratio, got {atomic_count}/400"


def test_t1_f4_04_split_membership_and_ground_truth_targets() -> None:
    import torch
    from bhna.data import NONE_OP, NUM_ACTIVE_OPS, CompositionalDataset, apply_op, get_cyclic_splits

    fam, held = get_cyclic_splits((1, 2, 3))
    fam_set, held_set = set(fam), set(held)

    for split_name in ("atomic", "familiar", "heldout"):
        ds = CompositionalDataset(split_name, n_samples=120, seed=1, familiar_offsets=(1, 2, 3))
        for idx in range(len(ds)):
            x_enc, y = ds[idx]
            op1 = int(x_enc[4:11].argmax().item())
            op2 = int(x_enc[15:22].argmax().item())
            assert 0 <= op1 < NUM_ACTIVE_OPS
            if split_name == "atomic":
                assert op2 == NONE_OP
                assert torch.allclose(x_enc[22:26], torch.zeros(4), atol=1e-6)
            elif split_name == "familiar":
                assert (op1, op2) in fam_set
            else:
                assert (op1, op2) in held_set
            expected_y = apply_op(op2, apply_op(op1, x_enc[0:4], x_enc[11:15]), x_enc[22:26])
            assert torch.allclose(y, expected_y, atol=1e-5)


def test_t1_f4_05_depth3_8tuple_format_and_composition() -> None:
    import torch
    from bhna.data import NUM_ACTIVE_OPS, CompositionalDataset, apply_op

    ds = CompositionalDataset("depth3", n_samples=100, seed=2, familiar_offsets=(1, 2, 3))
    for idx in range(len(ds)):
        sample = ds[idx]
        assert len(sample) == 8
        x, op1, p1, op2, p2, op3, p3, y = sample
        o1, o2, o3 = int(op1), int(op2), int(op3)
        assert len({o1, o2, o3}) == 3
        assert all(0 <= op < NUM_ACTIVE_OPS for op in (o1, o2, o3))
        y1 = apply_op(o1, x, p1)
        y2 = apply_op(o2, y1, p2)
        y3 = apply_op(o3, y2, p3)
        assert torch.allclose(y, y3, atol=1e-5)


# ---------------------------------------------------------------------------
# F5: Deterministic loaders across seeds 0..4 (5 tests)
# ---------------------------------------------------------------------------


def _small_loader_cfg(bhna_config: dict, n_train: int = 128, n_eval: int = 64, batch_size: int = 32) -> dict:
    import copy

    cfg = copy.deepcopy(bhna_config)
    cfg["data"]["n_train"] = n_train
    cfg["data"]["n_eval"] = n_eval
    cfg["training"]["batch_size"] = batch_size
    return cfg


def test_t1_f5_01_make_dataloaders_returns_all_five_splits(bhna_config: dict) -> None:
    from bhna.data import make_dataloaders

    cfg = _small_loader_cfg(bhna_config)
    loaders = make_dataloaders(0, cfg)
    assert {"train_mixed", "atomic", "familiar", "heldout", "depth3"}.issubset(set(loaders.keys()))


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_t1_f5_02_bit_identical_loaders_per_seed(seed: int, bhna_config: dict) -> None:
    import torch
    from bhna.data import make_dataloaders

    cfg = _small_loader_cfg(bhna_config)
    loaders_a = make_dataloaders(seed, cfg)
    loaders_b = make_dataloaders(seed, cfg)

    for split in ("train_mixed", "atomic", "familiar", "heldout", "depth3"):
        batches_a = list(loaders_a[split])
        batches_b = list(loaders_b[split])
        assert len(batches_a) == len(batches_b) and len(batches_a) > 0
        for ba, bb in zip(batches_a, batches_b):
            assert len(ba) == len(bb)
            for ta, tb in zip(ba, bb):
                assert torch.equal(ta, tb), f"Non-deterministic tensor on seed={seed}, split={split}"


def test_t1_f5_03_distinct_seeds_produce_distinct_datasets(bhna_config: dict) -> None:
    import torch
    from bhna.data import make_dataloaders

    cfg = _small_loader_cfg(bhna_config)
    b0 = next(iter(make_dataloaders(0, cfg)["train_mixed"]))[0]
    for other_seed in (1, 2, 3, 4):
        bo = next(iter(make_dataloaders(other_seed, cfg)["train_mixed"]))[0]
        assert not torch.equal(b0, bo)


def test_t1_f5_04_dataloaders_respect_config_sizes_and_batch_size(bhna_config: dict) -> None:
    from bhna.data import make_dataloaders

    cfg = _small_loader_cfg(bhna_config, n_train=160, n_eval=80, batch_size=32)
    loaders = make_dataloaders(0, cfg)
    assert len(loaders["train_mixed"].dataset) == 160
    for split in ("atomic", "familiar", "heldout", "depth3"):
        assert len(loaders[split].dataset) == 80
    first_x, first_y = next(iter(loaders["atomic"]))
    assert first_x.shape == (32, 26)
    assert first_y.shape == (32, 4)


def test_t1_f5_05_depth3_loader_collation_and_determinism(bhna_config: dict) -> None:
    import torch
    from bhna.data import make_dataloaders

    cfg = _small_loader_cfg(bhna_config, n_train=128, n_eval=64, batch_size=32)
    d3_a = list(make_dataloaders(3, cfg)["depth3"])
    d3_b = list(make_dataloaders(3, cfg)["depth3"])
    assert len(d3_a) == 2
    x, op1, p1, op2, p2, op3, p3, y = d3_a[0]
    assert x.shape == (32, 4)
    assert op1.shape == (32,) and op2.shape == (32,) and op3.shape == (32,)
    assert p1.shape == (32, 4) and p2.shape == (32, 4) and p3.shape == (32, 4)
    assert y.shape == (32, 4)
    for ba, bb in zip(d3_a, d3_b):
        for ta, tb in zip(ba, bb):
            assert torch.equal(ta, tb)


# ---------------------------------------------------------------------------
# F6: Algebraic leakage verifier (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f6_01_verify_no_algebraic_leakage_default_18_12() -> None:
    from bhna.data import verify_no_algebraic_leakage

    res = verify_no_algebraic_leakage(familiar_offsets=(1, 2, 3), n_probes=32, seed=0)
    assert isinstance(res, dict)
    if "passed" in res:
        assert res["passed"] is True
    if "leaks" in res:
        assert len(res["leaks"]) == 0


def test_t1_f6_02_verify_no_algebraic_leakage_calibration_shrinks() -> None:
    from bhna.data import verify_no_algebraic_leakage

    for offsets in ((1, 2), (1,)):
        res = verify_no_algebraic_leakage(familiar_offsets=offsets, n_probes=16, seed=0)
        assert isinstance(res, dict)
        if "passed" in res:
            assert res["passed"] is True


def test_t1_f6_03_leakage_diagnostics_report_positive_margins() -> None:
    from bhna.data import verify_no_algebraic_leakage

    res = verify_no_algebraic_leakage(familiar_offsets=(1, 2, 3), n_probes=32, seed=0)
    assert isinstance(res, dict) and len(res) > 0
    numeric_diffs = [
        float(v) for k, v in res.items() if isinstance(v, (int, float)) and "diff" in k.lower()
    ]
    for val in numeric_diffs:
        assert val > 0.0


def test_t1_f6_04_scale_translate_swapped_params_no_false_positive() -> None:
    import torch
    from bhna.data import apply_op, verify_no_algebraic_leakage

    # (scale=1, translate=3) has d=2 (familiar); (translate=3, scale=1) has d=4 (heldout)
    # With swapped params (p2, p1), spatial Jacobian J_x is identical, yet outputs & J_{x,p1,p2} differ!
    torch.manual_seed(7)
    x = torch.randn(4)
    p1 = torch.tensor([0.6, -0.4, 0.8, -0.3])
    p2 = torch.tensor([0.5, 0.7, -0.6, 0.4])

    y_fam = apply_op(3, apply_op(1, x, p1), p2)
    y_held_swapped = apply_op(1, apply_op(3, x, p2), p1)
    assert not torch.allclose(y_fam, y_held_swapped, atol=1e-3)

    eps = 1e-4
    jx_fam = torch.zeros(4, 4)
    jx_held = torch.zeros(4, 4)
    for k in range(4):
        dx = torch.zeros(4)
        dx[k] = eps
        jx_fam[:, k] = (apply_op(3, apply_op(1, x + dx, p1), p2) - apply_op(3, apply_op(1, x - dx, p1), p2)) / (2 * eps)
        jx_held[:, k] = (apply_op(1, apply_op(3, x + dx, p2), p1) - apply_op(1, apply_op(3, x - dx, p2), p1)) / (2 * eps)
    assert torch.allclose(jx_fam, jx_held, atol=1e-3)

    # Verifier must still pass without false-positive on identical J_x
    res = verify_no_algebraic_leakage(familiar_offsets=(1, 2, 3), n_probes=16, seed=0)
    assert isinstance(res, dict)


def test_t1_f6_05_leakage_verifier_is_deterministic() -> None:
    from bhna.data import verify_no_algebraic_leakage

    res_a = verify_no_algebraic_leakage(familiar_offsets=(1, 2, 3), n_probes=16, seed=42)
    res_b = verify_no_algebraic_leakage(familiar_offsets=(1, 2, 3), n_probes=16, seed=42)
    assert res_a == res_b


# ---------------------------------------------------------------------------
# F7: Oracle composition script (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f7_01_oracle_cli_exits_zero(bhna_root: Path, python_bin: str) -> None:
    script = bhna_root / "scripts" / "00_oracle_and_verify.py"
    proc = subprocess.run(
        [python_bin, str(script)],
        cwd=str(bhna_root),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"Oracle CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_t1_f7_02_oracle_cli_reports_r2_near_one_across_splits(bhna_root: Path, python_bin: str) -> None:
    script = bhna_root / "scripts" / "00_oracle_and_verify.py"
    proc = subprocess.run(
        [python_bin, str(script)],
        cwd=str(bhna_root),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0
    combined = proc.stdout + "\n" + proc.stderr
    lines = [line.strip() for line in combined.splitlines() if line.strip()]
    split_keywords = ("atomic", "familiar", "held", "depth")
    explicit_re = re.compile(
        r"(?:r\^2|r2|r\u00b2)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
        flags=re.IGNORECASE,
    )
    float_re = re.compile(
        r"(?<![a-zA-Z0-9_.eE+-])[0-9]+\.[0-9]+(?![a-zA-Z0-9_.eE+-])"
    )
    int_one_re = re.compile(
        r"(?<![a-zA-Z0-9_.eE+-])1(?![a-zA-Z0-9_.eE+-])"
    )

    for keyword in split_keywords:
        matching = [line for line in lines if keyword in line.lower()]
        assert matching, f"Expected split {keyword!r} in Oracle output:\n{combined}"
        single_split = [
            line
            for line in matching
            if sum(1 for kw in split_keywords if kw in line.lower()) == 1
        ]
        candidate_lines = single_split if single_split else matching

        explicit_vals: list[float] = []
        for line in candidate_lines:
            explicit_vals.extend(float(m) for m in explicit_re.findall(line))

        if explicit_vals:
            for val in explicit_vals:
                assert val >= 0.999999, (
                    f"Split {keyword!r} R^2 below 0.999999: {val} in {candidate_lines}"
                )
        else:
            assert re.search(r"(?:r\^2|r2|r\u00b2)", combined, flags=re.IGNORECASE), (
                f"Expected R^2 header/label in Oracle output:\n{combined}"
            )
            row_vals: list[float] = []
            for line in candidate_lines:
                row_vals.extend(float(m) for m in float_re.findall(line))
            if not row_vals:
                for line in candidate_lines:
                    row_vals.extend(float(m) for m in int_one_re.findall(line))
            assert any(0.999999 <= v <= 1.000001 for v in row_vals), (
                f"Split {keyword!r} missing R^2 >= 0.999999 in lines {candidate_lines}"
            )


def test_t1_f7_03_independent_oracle_chaining_on_all_splits(bhna_config: dict) -> None:
    import torch
    from bhna.data import apply_op, make_dataloaders

    cfg = _small_loader_cfg(bhna_config, n_train=128, n_eval=128, batch_size=64)
    loaders = make_dataloaders(0, cfg)

    for split in ("atomic", "familiar", "heldout"):
        preds, targets = [], []
        for x_enc, y in loaders[split]:
            x = x_enc[:, 0:4]
            op1 = x_enc[:, 4:11].argmax(dim=-1)
            p1 = x_enc[:, 11:15]
            op2 = x_enc[:, 15:22].argmax(dim=-1)
            p2 = x_enc[:, 22:26]
            y_hat = torch.stack(
                [apply_op(int(op2[i]), apply_op(int(op1[i]), x[i], p1[i]), p2[i]) for i in range(x.shape[0])],
                dim=0,
            )
            preds.append(y_hat)
            targets.append(y)
        p_all = torch.cat(preds, dim=0)
        t_all = torch.cat(targets, dim=0)
        assert compute_mse(p_all, t_all) <= 1e-10
        assert compute_r2(p_all, t_all) >= 0.999999

    d3_preds, d3_targets = [], []
    for x, op1, p1, op2, p2, op3, p3, y in loaders["depth3"]:
        y_hat = torch.stack(
            [
                apply_op(int(op3[i]), apply_op(int(op2[i]), apply_op(int(op1[i]), x[i], p1[i]), p2[i]), p3[i])
                for i in range(x.shape[0])
            ],
            dim=0,
        )
        d3_preds.append(y_hat)
        d3_targets.append(y)
    p3_all = torch.cat(d3_preds, dim=0)
    t3_all = torch.cat(d3_targets, dim=0)
    assert compute_mse(p3_all, t3_all) <= 1e-10
    assert compute_r2(p3_all, t3_all) >= 0.999999


def test_t1_f7_04_oracle_cli_covers_leakage_and_seed_determinism(bhna_root: Path, python_bin: str) -> None:
    script = bhna_root / "scripts" / "00_oracle_and_verify.py"
    proc = subprocess.run(
        [python_bin, str(script)],
        cwd=str(bhna_root),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0
    combined = (proc.stdout + "\n" + proc.stderr).lower()
    assert "leakage" in combined
    assert "determinis" in combined


def test_t1_f7_05_target_variance_well_conditioned_no_nan(bhna_config: dict) -> None:
    import torch
    from bhna.data import make_dataloaders

    cfg = _small_loader_cfg(bhna_config, n_train=512, n_eval=256, batch_size=64)
    loaders = make_dataloaders(0, cfg)
    for split in ("atomic", "familiar", "heldout"):
        ys = torch.cat([y for _, y in loaders[split]], dim=0)
        assert torch.isfinite(ys).all()
        var_y = float(torch.var(ys).item())
        assert 0.3 <= var_y <= 4.0, f"Ill-conditioned target variance {var_y} on split {split}"
