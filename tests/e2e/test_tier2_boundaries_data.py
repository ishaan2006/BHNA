"""Tier 2 boundary, edge-case, and negative tests for F1-F7."""

from __future__ import annotations

import copy
import subprocess
from pathlib import Path

import pytest

from e2e_helpers import compute_r2, slice_bounds, validate_budget_and_slices

pytestmark = pytest.mark.tier2


# ---------------------------------------------------------------------------
# F1: Package & runtime boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f1_01_import_bhna_from_outside_working_dir(
    tmp_path: Path, bhna_root: Path, python_bin: str
) -> None:
    env_code = (
        f"import sys; sys.path.insert(0, {str(bhna_root)!r}); "
        "import bhna, bhna.data, bhna.substrate; print('OK')"
    )
    proc = subprocess.run(
        [python_bin, "-c", env_code],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Import from tmp_path failed: {proc.stderr}"
    assert "OK" in proc.stdout


def test_t2_f1_02_import_has_no_side_effects_on_artifacts(
    bhna_root: Path, checkpoints_dir: Path, results_dir: Path, python_bin: str
) -> None:
    before_ckpt = sorted(p.name for p in checkpoints_dir.iterdir())
    before_res = sorted(p.name for p in results_dir.iterdir())
    proc = subprocess.run(
        [python_bin, "-c", "import bhna, bhna.data, bhna.substrate"],
        cwd=str(bhna_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0
    assert sorted(p.name for p in checkpoints_dir.iterdir()) == before_ckpt
    assert sorted(p.name for p in results_dir.iterdir()) == before_res


def test_t2_f1_03_yaml_config_no_nan_or_unparsed_numerics(config_path: Path, bhna_config: dict) -> None:
    import math
    import yaml

    raw_text = config_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)
    assert parsed == bhna_config

    for key in ("in_dim", "d_model", "num_layers", "d_substrate", "reserve_units", "total_neuron_budget"):
        val = bhna_config["model"][key]
        assert isinstance(val, int) and not isinstance(val, bool)
    for key in ("alpha_V", "alpha_H"):
        val = float(bhna_config["model"][key])
        assert math.isfinite(val)


def test_t2_f1_04_package_modules_import_without_sys_exit(bhna_root: Path, python_bin: str) -> None:
    proc = subprocess.run(
        [python_bin, "-c", "import bhna.data; import bhna.substrate; print('IMPORTED')"],
        cwd=str(bhna_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0
    assert "IMPORTED" in proc.stdout


def test_t2_f1_05_pytest_collection_clean_on_unit_tests(bhna_root: Path, python_bin: str) -> None:
    tests_dir = bhna_root / "tests"
    unit_files = [str(p) for p in sorted(tests_dir.glob("test_*.py"))]
    if not unit_files:
        unit_files = [str(bhna_root / "tests" / "e2e" / "test_tier1_env_config_data.py")]
    proc = subprocess.run(
        [python_bin, "-m", "pytest", "--collect-only", "-q", *unit_files],
        cwd=str(bhna_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Collection failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# F2: Config & budget boundaries / negatives (6 tests)
# ---------------------------------------------------------------------------


def test_t2_f2_01_missing_root_key_or_wrong_in_dim_rejected(bhna_config: dict) -> None:
    bad_missing = copy.deepcopy(bhna_config)
    del bad_missing["slices"]
    with pytest.raises(KeyError):
        validate_budget_and_slices(bad_missing)

    bad_dim = copy.deepcopy(bhna_config)
    bad_dim["model"]["in_dim"] = 8
    with pytest.raises(ValueError):
        validate_budget_and_slices(bad_dim)


def test_t2_f2_02_proportional_expansion_valid_vs_inconsistent(bhna_config: dict) -> None:
    expanded = copy.deepcopy(bhna_config)
    expanded["model"]["d_substrate"] = 608
    expanded["model"]["total_neuron_budget"] = 608 + 128
    expanded["slices"]["G2"] = [112, 256]
    expanded["slices"]["general_active"] = [0, 256]
    cursor = 256
    for i in range(1, 7):
        expanded["slices"][f"S{i}_priv"] = [cursor, cursor + 40]
        cursor += 40
    expanded["slices"]["D_lin_priv"] = [cursor, cursor + 56]
    expanded["slices"]["D_vec_priv"] = [cursor + 56, cursor + 112]
    validate_budget_and_slices(expanded)

    inconsistent = copy.deepcopy(expanded)
    inconsistent["model"]["d_substrate"] = 512
    inconsistent["model"]["total_neuron_budget"] = 640
    with pytest.raises(ValueError):
        validate_budget_and_slices(inconsistent)


def test_t2_f2_03_nonzero_reserve_gate_rejected(bhna_config: dict) -> None:
    bad_v = copy.deepcopy(bhna_config)
    bad_v["model"]["alpha_V"] = 0.1
    with pytest.raises(ValueError):
        validate_budget_and_slices(bad_v)

    bad_h = copy.deepcopy(bhna_config)
    bad_h["model"]["alpha_H"] = -0.05
    with pytest.raises(ValueError):
        validate_budget_and_slices(bad_h)


def test_t2_f2_04_slice_gap_or_overlap_rejected(bhna_config: dict) -> None:
    bad_gap = copy.deepcopy(bhna_config)
    bad_gap["slices"]["S2_priv"][0] += 1
    with pytest.raises(ValueError):
        validate_budget_and_slices(bad_gap)

    bad_overlap = copy.deepcopy(bhna_config)
    bad_overlap["slices"]["S2_priv"][0] -= 1
    with pytest.raises(ValueError):
        validate_budget_and_slices(bad_overlap)


def test_t2_f2_05_calibration_cap_and_weight_decay_guardrails(bhna_config: dict) -> None:
    assert int(bhna_config["gates"]["max_calibration_rounds"]) <= 3
    assert float(bhna_config["training"]["weight_decay"]) == 0.0


def test_t2_f2_06_specialist_and_domain_slice_widths_invariant(bhna_config: dict) -> None:
    bounds = slice_bounds(bhna_config)
    for i in range(1, 7):
        s, e = bounds[f"S{i}_priv"]
        assert (e - s) == 40
    assert (bounds["D_lin_priv"][1] - bounds["D_lin_priv"][0]) == 56
    assert (bounds["D_vec_priv"][1] - bounds["D_vec_priv"][0]) == 56
    breakdown = bhna_config["slices"].get("specialist_breakdown", {})
    if breakdown:
        assert int(breakdown["private"]) == 24
        assert int(breakdown["sub"]) == 16


# ---------------------------------------------------------------------------
# F3: Six R^4 atomic ops & 26-dim encoder boundaries (6 tests)
# ---------------------------------------------------------------------------


def test_t2_f3_01_zero_parameter_identity_boundary() -> None:
    import torch
    from bhna.data import NONE_OP, apply_op

    x = torch.tensor([1.3, -0.7, 0.2, 2.5])
    p_zero = torch.zeros(4)
    for op_id in (0, 1, 2, 3, NONE_OP):
        assert torch.allclose(apply_op(op_id, x, p_zero), x, atol=1e-6)


def test_t2_f3_02_householder_near_zero_param_no_nan_or_inf() -> None:
    import torch
    from bhna.data import apply_op

    x = torch.tensor([1.0, -2.0, 0.5, 0.25])
    for eps_vec in (torch.full((4,), 1e-8), torch.zeros(4)):
        for op_id in (4, 5):
            y = apply_op(op_id, x, eps_vec)
            assert torch.isfinite(y).all(), f"Non-finite output for op={op_id}, p={eps_vec}"


def test_t2_f3_03_householder_collinear_and_orthogonal_boundaries() -> None:
    import torch
    from bhna.data import apply_op

    p = torch.tensor([2.0, 0.0, 0.0, 0.0])
    assert torch.allclose(apply_op(4, p, p), torch.zeros(4), atol=1e-6)
    assert torch.allclose(apply_op(5, p, p), -p, atol=1e-6)

    x_perp = torch.tensor([0.0, 1.5, -0.7, 0.3])
    assert torch.allclose(apply_op(4, x_perp, p), x_perp, atol=1e-6)
    assert torch.allclose(apply_op(5, x_perp, p), x_perp, atol=1e-6)


def test_t2_f3_04_invalid_op_id_raises_error() -> None:
    import torch
    from bhna.data import apply_op, encode_sample

    x = torch.randn(4)
    p = torch.ones(4)
    for bad_op in (-1, 7, 99):
        with pytest.raises((ValueError, IndexError)):
            apply_op(bad_op, x, p)
        with pytest.raises((ValueError, IndexError)):
            encode_sample(x, bad_op, p, 0, p)


def test_t2_f3_05_extreme_params_and_batch_shapes() -> None:
    import torch
    from bhna.data import apply_op, encode_sample

    p_ext = torch.tensor([1.0, -1.0, 1.0, -1.0])
    for shape in ((4,), (1, 4), (256, 4)):
        x = torch.randn(*shape)
        p = p_ext.expand(*shape)
        for op_id in range(7):
            y = apply_op(op_id, x, p)
            assert y.shape == shape
            assert torch.isfinite(y).all()

    enc_1 = encode_sample(torch.randn(1, 4), torch.tensor([0]), torch.ones(1, 4), torch.tensor([6]), torch.zeros(1, 4))
    assert enc_1.shape == (1, 26)


def test_t2_f3_06_all_active_pairs_non_commutative_under_order_swap() -> None:
    import torch
    from bhna.data import NUM_ACTIVE_OPS, apply_op

    torch.manual_seed(31)
    x = torch.randn(8, 4)
    p1 = torch.tensor([0.8, -0.5, 0.6, -0.3]).expand_as(x)
    p2 = torch.tensor([-0.4, 0.9, -0.7, 0.5]).expand_as(x)

    for i in range(NUM_ACTIVE_OPS):
        for j in range(i + 1, NUM_ACTIVE_OPS):
            y_ij = apply_op(j, apply_op(i, x, p1), p2)
            y_ji_same = apply_op(i, apply_op(j, x, p2), p1)
            max_diff = float(torch.max(torch.abs(y_ij - y_ji_same)).item())
            assert max_diff > 1e-3, f"Pair ({i}, {j}) unexpectedly commuted (diff={max_diff})"


# ---------------------------------------------------------------------------
# F4: Cyclic splits & depth-3 boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f4_01_cyclic_split_extremes_and_invalid_offsets() -> None:
    from bhna.data import get_cyclic_splits

    fam1, held1 = get_cyclic_splits((1,))
    assert len(fam1) == 6 and len(held1) == 24

    fam5, held5 = get_cyclic_splits((1, 2, 3, 4, 5))
    assert len(fam5) == 30 and len(held5) == 0

    for bad_offsets in ((), (0,), (6,)):
        try:
            fam_b, held_b = get_cyclic_splits(bad_offsets)
            assert len(fam_b) == 0 and len(held_b) == 30
            assert all(i != j for i, j in fam_b + held_b)
        except ValueError:
            pass


def test_t2_f4_02_no_diagonal_self_pairs_in_any_split() -> None:
    from bhna.data import get_cyclic_splits

    for offsets in ((1, 2, 3), (1, 2), (1,)):
        fam, held = get_cyclic_splits(offsets)
        assert all(i != j for i, j in fam)
        assert all(i != j for i, j in held)


def test_t2_f4_03_dataset_tiny_sizes_and_invalid_split() -> None:
    from bhna.data import CompositionalDataset

    ds0 = CompositionalDataset("atomic", n_samples=0, seed=0)
    assert len(ds0) == 0
    ds1 = CompositionalDataset("depth3", n_samples=1, seed=0)
    assert len(ds1) == 1 and len(ds1[0]) == 8

    with pytest.raises(ValueError):
        CompositionalDataset("unknown_split_xyz", n_samples=10, seed=0)


def test_t2_f4_04_depth3_never_repeats_ops_or_uses_none_op() -> None:
    from bhna.data import NONE_OP, CompositionalDataset

    ds = CompositionalDataset("depth3", n_samples=200, seed=4)
    for idx in range(len(ds)):
        _, op1, _, op2, _, op3, _, _ = ds[idx]
        ops = [int(op1), int(op2), int(op3)]
        assert NONE_OP not in ops
        assert len(set(ops)) == 3


def test_t2_f4_05_min_param_norm_enforced_for_active_ops() -> None:
    import torch
    from bhna.data import NONE_OP, CompositionalDataset

    min_norm = 0.25
    ds_fam = CompositionalDataset("familiar", n_samples=100, seed=0, min_param_norm=min_norm)
    for idx in range(len(ds_fam)):
        x_enc, _ = ds_fam[idx]
        p1, p2 = x_enc[11:15], x_enc[22:26]
        assert float(torch.linalg.norm(p1).item()) >= min_norm - 1e-6
        assert float(torch.linalg.norm(p2).item()) >= min_norm - 1e-6

    ds_atom = CompositionalDataset("atomic", n_samples=50, seed=0, min_param_norm=min_norm)
    for idx in range(len(ds_atom)):
        x_enc, _ = ds_atom[idx]
        assert int(x_enc[15:22].argmax().item()) == NONE_OP
        assert float(torch.linalg.norm(x_enc[11:15]).item()) >= min_norm - 1e-6
        assert torch.allclose(x_enc[22:26], torch.zeros(4), atol=1e-6)


# ---------------------------------------------------------------------------
# F5: Deterministic loader boundaries (5 tests)
# ---------------------------------------------------------------------------


def _loader_cfg(bhna_config: dict, n_train: int = 64, n_eval: int = 32, batch_size: int = 16) -> dict:
    cfg = copy.deepcopy(bhna_config)
    cfg["data"]["n_train"] = n_train
    cfg["data"]["n_eval"] = n_eval
    cfg["training"]["batch_size"] = batch_size
    return cfg


def test_t2_f5_01_boundary_seeds_0_and_4_and_invalid_seed_type(bhna_config: dict) -> None:
    import torch
    from bhna.data import make_dataloaders

    cfg = _loader_cfg(bhna_config)
    for s in (0, 4):
        l1 = make_dataloaders(s, cfg)
        l2 = make_dataloaders(s, cfg)
        assert torch.equal(next(iter(l1["atomic"]))[0], next(iter(l2["atomic"]))[0])

    with pytest.raises((TypeError, ValueError)):
        make_dataloaders("not_an_int", cfg)  # type: ignore[arg-type]


def test_t2_f5_02_eval_loaders_deterministic_across_reiterations(bhna_config: dict) -> None:
    import torch
    from bhna.data import make_dataloaders

    cfg = _loader_cfg(bhna_config)
    loaders = make_dataloaders(1, cfg)
    for split in ("atomic", "familiar", "heldout", "depth3"):
        pass1 = list(loaders[split])
        pass2 = list(loaders[split])
        for b1, b2 in zip(pass1, pass2):
            for t1, t2 in zip(b1, b2):
                assert torch.equal(t1, t2)


def test_t2_f5_03_batch_size_greater_than_n_eval_drops_nothing(bhna_config: dict) -> None:
    from bhna.data import make_dataloaders

    cfg = _loader_cfg(bhna_config, n_train=32, n_eval=10, batch_size=256)
    loaders = make_dataloaders(0, cfg)
    batches = list(loaders["atomic"])
    assert len(batches) == 1
    assert batches[0][0].shape == (10, 26)


def test_t2_f5_04_num_workers_zero_clean_iteration(bhna_config: dict) -> None:
    from bhna.data import make_dataloaders

    cfg = _loader_cfg(bhna_config)
    cfg["data"]["num_workers"] = 0
    loaders = make_dataloaders(2, cfg)
    for split, loader in loaders.items():
        assert loader.num_workers == 0
        batches = list(loader)
        assert len(batches) > 0, f"Empty split {split}"


def test_t2_f5_05_reverse_seed_order_no_global_rng_pollution(bhna_config: dict) -> None:
    import torch
    from bhna.data import CompositionalDataset

    fwd = {s: CompositionalDataset("familiar", 20, s)[0][0] for s in (0, 1, 2, 3, 4)}
    rev = {s: CompositionalDataset("familiar", 20, s)[0][0] for s in (4, 3, 2, 1, 0)}
    for s in (0, 1, 2, 3, 4):
        assert torch.equal(fwd[s], rev[s])


# ---------------------------------------------------------------------------
# F6: Leakage verifier boundaries & negative controls (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f6_01_minimal_and_larger_probe_counts() -> None:
    from bhna.data import verify_no_algebraic_leakage

    res_1 = verify_no_algebraic_leakage(familiar_offsets=(1, 2, 3), n_probes=1, seed=0)
    res_64 = verify_no_algebraic_leakage(familiar_offsets=(1, 2, 3), n_probes=64, seed=0)
    assert isinstance(res_1, dict) and isinstance(res_64, dict)


def test_t2_f6_02_absurdly_loose_atol_triggers_leakage_failure() -> None:
    from bhna.data import verify_no_algebraic_leakage

    failed_or_flagged = False
    try:
        res = verify_no_algebraic_leakage(familiar_offsets=(1, 2, 3), n_probes=8, seed=0, atol=100.0)
        if isinstance(res, dict) and (res.get("passed") is False or res.get("leaked") is True):
            failed_or_flagged = True
    except Exception:
        failed_or_flagged = True
    assert failed_or_flagged, "Verifier did not fail/flag under atol=100.0 (tautological check!)"


def test_t2_f6_03_swapped_params_full_jacobian_distinguishes_scale_translate() -> None:
    import torch
    from bhna.data import apply_op

    x = torch.tensor([0.4, -0.9, 1.1, -0.3])
    p1 = torch.tensor([0.7, -0.5, 0.8, 0.3])
    p2 = torch.tensor([-0.6, 0.4, -0.3, 0.9])

    # Compare dy/dp2 for (scale=1, translate=3)(x, p1, p2) vs (translate=3, scale=1)(x, p2, p1)
    eps = 1e-4
    jp2_fam = torch.zeros(4, 4)
    jp2_held = torch.zeros(4, 4)
    for k in range(4):
        dp = torch.zeros(4)
        dp[k] = eps
        jp2_fam[:, k] = (
            apply_op(3, apply_op(1, x, p1), p2 + dp) - apply_op(3, apply_op(1, x, p1), p2 - dp)
        ) / (2 * eps)
        jp2_held[:, k] = (
            apply_op(1, apply_op(3, x, p2 + dp), p1) - apply_op(1, apply_op(3, x, p2 - dp), p1)
        ) / (2 * eps)
    assert not torch.allclose(jp2_fam, jp2_held, atol=1e-3)


def test_t2_f6_04_jacobian_finite_diff_eps_stability() -> None:
    from bhna.data import verify_no_algebraic_leakage

    for jac_eps in (1e-5, 1e-3):
        res = verify_no_algebraic_leakage(familiar_offsets=(1, 2, 3), n_probes=8, seed=0, jac_eps=jac_eps)
        assert isinstance(res, dict)


def test_t2_f6_05_empty_heldout_split_and_identical_pair_detection() -> None:
    import torch
    from bhna.data import apply_op, verify_no_algebraic_leakage

    # When familiar_offsets=(1,2,3,4,5), heldout is empty -> should pass cleanly without division-by-zero
    res = verify_no_algebraic_leakage(familiar_offsets=(1, 2, 3, 4, 5), n_probes=8, seed=0)
    assert isinstance(res, dict)

    # Identical pair yields exact 0 diff (< 1e-3), confirming output diff metric catches true duplicates
    x = torch.randn(8, 4)
    p1 = torch.randn(8, 4)
    p2 = torch.randn(8, 4)
    y_a = apply_op(2, apply_op(0, x, p1), p2)
    y_b = apply_op(2, apply_op(0, x, p1), p2)
    assert float(torch.max(torch.abs(y_a - y_b)).item()) < 1e-6


# ---------------------------------------------------------------------------
# F7: Oracle boundaries & non-tautological checks (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f7_01_oracle_cli_unknown_flag_exits_nonzero(bhna_root: Path, python_bin: str) -> None:
    script = bhna_root / "scripts" / "00_oracle_and_verify.py"
    proc = subprocess.run(
        [python_bin, str(script), "--definitely-invalid-flag-xyz"],
        cwd=str(bhna_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0


def test_t2_f7_02_r2_helper_non_tautological_on_zero_and_constant_preds() -> None:
    import torch

    y_true = torch.tensor([[1.0, -2.0, 0.5, 3.0], [-1.0, 2.0, -0.5, -3.0], [0.2, 0.4, -0.6, 0.8]])
    y_zero = torch.zeros_like(y_true)
    y_mean = torch.mean(y_true, dim=0, keepdim=True).expand_as(y_true)
    assert compute_r2(y_zero, y_true) <= 0.0
    assert compute_r2(y_mean, y_true) == pytest.approx(0.0, abs=1e-6)
    assert compute_r2(y_true, y_true) == pytest.approx(1.0, abs=1e-9)


def test_t2_f7_03_oracle_works_on_calibrated_shrunk_splits(bhna_config: dict) -> None:
    import torch
    from bhna.data import apply_op, make_dataloaders

    for offsets in ([1, 2], [1]):
        cfg = _loader_cfg(bhna_config, n_train=64, n_eval=64, batch_size=32)
        cfg["data"]["familiar_offsets"] = offsets
        cfg["data"]["heldout_offsets"] = [d for d in (1, 2, 3, 4, 5) if d not in offsets]
        loaders = make_dataloaders(0, cfg)
        for split in ("atomic", "familiar", "heldout"):
            preds, targets = [], []
            for x_enc, y in loaders[split]:
                x, p1, p2 = x_enc[:, 0:4], x_enc[:, 11:15], x_enc[:, 22:26]
                op1, op2 = x_enc[:, 4:11].argmax(-1), x_enc[:, 15:22].argmax(-1)
                preds.append(
                    torch.stack([apply_op(int(op2[i]), apply_op(int(op1[i]), x[i], p1[i]), p2[i]) for i in range(len(x))])
                )
                targets.append(y)
            assert compute_r2(torch.cat(preds), torch.cat(targets)) >= 0.999999


def test_t2_f7_04_depth3_oracle_sensitive_to_op_order(bhna_config: dict) -> None:
    import torch
    from bhna.data import apply_op, make_dataloaders

    cfg = _loader_cfg(bhna_config, n_train=64, n_eval=64, batch_size=64)
    x, op1, p1, op2, p2, op3, p3, y = next(iter(make_dataloaders(0, cfg)["depth3"]))
    y_correct = torch.stack(
        [apply_op(int(op3[i]), apply_op(int(op2[i]), apply_op(int(op1[i]), x[i], p1[i]), p2[i]), p3[i]) for i in range(len(x))]
    )
    y_swapped = torch.stack(
        [apply_op(int(op2[i]), apply_op(int(op3[i]), apply_op(int(op1[i]), x[i], p1[i]), p3[i]), p2[i]) for i in range(len(x))]
    )
    assert compute_r2(y_correct, y) >= 0.999999
    assert compute_r2(y_swapped, y) < 0.95


def test_t2_f7_05_oracle_cli_creates_no_side_effect_files(
    bhna_root: Path, checkpoints_dir: Path, results_dir: Path, python_bin: str
) -> None:
    before_ckpt = sorted(p.name for p in checkpoints_dir.iterdir())
    before_res = sorted(p.name for p in results_dir.iterdir())
    proc = subprocess.run(
        [python_bin, str(bhna_root / "scripts" / "00_oracle_and_verify.py")],
        cwd=str(bhna_root),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0
    assert sorted(p.name for p in checkpoints_dir.iterdir()) == before_ckpt
    assert sorted(p.name for p in results_dir.iterdir()) == before_res
