"""Unit and integration tests for Stage 1 R^4 benchmark, determinism, leakage, and Oracle (F3-F7)."""

from __future__ import annotations

import copy
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

import bhna.data as data_mod
from bhna.data import (
    IN_DIM,
    NONE_OP,
    NUM_ACTIVE_OPS,
    OP_NAMES,
    CompositionalDataset,
    apply_op,
    encode_sample,
    get_cyclic_splits,
    make_dataloaders,
    verify_no_algebraic_leakage,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "bhna_v1.yaml"
ORACLE_SCRIPT = REPO_ROOT / "scripts" / "00_oracle_and_verify.py"


def _load_cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _op_matrix(op_id: int, p: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(4, dtype=p.dtype)
    cols = [apply_op(op_id, eye[i], p) for i in range(4)]
    return torch.stack(cols, dim=1)


def test_constants_and_atomic_ops() -> None:
    assert OP_NAMES == ("rotate", "scale", "shear", "translate", "project", "reflect", "NONE")
    assert NUM_ACTIVE_OPS == 6
    assert NONE_OP == 6
    assert IN_DIM == 26

    gen = torch.Generator().manual_seed(42)
    x = torch.randn((16, 4), generator=gen)
    p = torch.tensor([0.7, -0.5, 0.9, -0.3], dtype=torch.float32)

    # 0: rotate -> SO(4) orthogonal, det == 1, mixes across planes, p=0 -> identity
    rot_mat = _op_matrix(0, p)
    assert torch.allclose(rot_mat.T @ rot_mat, torch.eye(4), atol=1e-5)
    assert torch.isclose(torch.linalg.det(rot_mat), torch.tensor(1.0), atol=1e-5)
    assert int((rot_mat.abs() > 1e-3).sum().item()) > 4
    assert torch.allclose(apply_op(0, x, torch.zeros(4)), x, atol=1e-6)

    # 1: scale -> exact x * exp(0.35 * p)
    assert torch.allclose(apply_op(1, x, p), x * torch.exp(0.35 * p), atol=1e-6)

    # 2: shear -> upper triangular, diag=1, det=1, linear in p, x[:, 3] invariant
    shear_mat = _op_matrix(2, p)
    assert torch.allclose(torch.diag(shear_mat), torch.ones(4), atol=1e-6)
    assert torch.allclose(torch.tril(shear_mat, diagonal=-1), torch.zeros((4, 4)), atol=1e-6)
    assert int((torch.triu(shear_mat, diagonal=1).abs() > 1e-4).sum().item()) >= 3
    assert torch.allclose(_op_matrix(2, 2.0 * p) - torch.eye(4), 2.0 * (shear_mat - torch.eye(4)), atol=1e-5)
    assert torch.allclose(apply_op(2, x, p)[:, 3], x[:, 3], atol=1e-6)

    # 3: translate -> exact x + 0.5 * p
    assert torch.allclose(apply_op(3, x, p), x + 0.5 * p, atol=1e-6)

    # 4: project -> idempotent and orthogonal to p
    proj1 = apply_op(4, x, p)
    proj2 = apply_op(4, proj1, p)
    assert torch.allclose(proj1, proj2, atol=1e-5)
    assert torch.allclose((proj1 * p).sum(dim=-1), torch.zeros(16), atol=1e-5)

    # 5: reflect -> involution and norm-preserving
    refl1 = apply_op(5, x, p)
    refl2 = apply_op(5, refl1, p)
    assert torch.allclose(refl2, x, atol=1e-5)
    assert torch.allclose(refl1.norm(dim=-1), x.norm(dim=-1), atol=1e-5)

    # 6: NONE -> identity
    assert torch.allclose(apply_op(NONE_OP, x, p), x, atol=1e-6)

    # Guarded near-zero p on project & reflect (must remain finite)
    for tiny_p in (torch.zeros(4), torch.full((4,), 1e-8)):
        for op_id in (4, 5):
            out = apply_op(op_id, x, tiny_p)
            assert torch.isfinite(out).all()
            assert torch.allclose(out, x, atol=1e-6)

    # Single (4,) vs batched (1, 4) and (16, 4)
    for op_id in range(NONE_OP + 1):
        single = apply_op(op_id, x[0], p)
        batched_one = apply_op(op_id, x[:1], p)
        assert single.shape == (4,)
        assert batched_one.shape == (1, 4)
        assert torch.allclose(single, batched_one[0], atol=1e-6)

    # Invalid op_id rejection
    for bad_op in (-1, 7, 99, True, False):
        with pytest.raises((ValueError, IndexError)):
            apply_op(bad_op, x[0], p)  # type: ignore[arg-type]


def test_non_commutativity_and_variance() -> None:
    gen = torch.Generator().manual_seed(31)
    x = torch.randn((64, 4), generator=gen)
    p1 = torch.empty((64, 4)).uniform_(-1.0, 1.0, generator=gen)
    p2 = torch.empty((64, 4)).uniform_(-1.0, 1.0, generator=gen)

    for i in range(NUM_ACTIVE_OPS):
        for j in range(i + 1, NUM_ACTIVE_OPS):
            y_ij = apply_op(j, apply_op(i, x, p1), p2)
            y_ji = apply_op(i, apply_op(j, x, p2), p1)
            max_diff = float((y_ij - y_ji).abs().max().item())
            assert max_diff > 1e-2, f"Ops ({i}, {j}) nearly commute: max_diff={max_diff}"

    for split in ("atomic", "familiar", "heldout", "depth3"):
        ds = CompositionalDataset(split=split, n_samples=1024, seed=0)
        y = ds.y
        var_y = float(y.var().item())
        assert 0.3 <= var_y <= 3.0, f"Unconditioned Var(y)={var_y} on {split}"


def test_encode_sample_layout() -> None:
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    p1 = torch.tensor([0.5, -0.5, 0.25, -0.25])
    p2 = torch.zeros(4)

    enc = encode_sample(x, 2, p1, NONE_OP, p2)
    assert enc.shape == (26,)
    assert torch.allclose(enc[0:4], x)
    assert torch.allclose(enc[4:11], torch.tensor([0, 0, 1, 0, 0, 0, 0], dtype=torch.float32))
    assert torch.allclose(enc[11:15], p1)
    assert torch.allclose(enc[15:22], torch.tensor([0, 0, 0, 0, 0, 0, 1], dtype=torch.float32))
    assert torch.allclose(enc[22:26], p2)

    xb = x.unsqueeze(0).repeat(5, 1)
    op1b = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
    op2b = torch.tensor([6, 6, 5, 1, 0], dtype=torch.long)
    p1b = p1.unsqueeze(0).repeat(5, 1)
    p2b = torch.ones((5, 4))
    enc_b = encode_sample(xb, op1b, p1b, op2b, p2b)
    assert enc_b.shape == (5, 26)
    assert torch.allclose(enc_b[2, 4:11], enc[4:11])
    assert enc_b[0, 15 + 6] == 1.0

    for bad_op in (-1, 7, True):
        with pytest.raises((ValueError, IndexError)):
            encode_sample(x, bad_op, p1, 0, p2)  # type: ignore[arg-type]


def test_cyclic_splits_and_r4_shrinks() -> None:
    fam18, held12 = get_cyclic_splits((1, 2, 3))
    assert len(fam18) == 18 and len(held12) == 12
    assert set(fam18).isdisjoint(set(held12))
    assert all(a != b for a, b in fam18 + held12)
    assert len(set(fam18) | set(held12)) == 30

    fam12, held18 = get_cyclic_splits((1, 2))
    assert len(fam12) == 12 and len(held18) == 18
    assert set(fam12).isdisjoint(set(held18))

    fam6, held24 = get_cyclic_splits((1,))
    assert len(fam6) == 6 and len(held24) == 24
    assert set(fam6).isdisjoint(set(held24))

    fam30, held0 = get_cyclic_splits((1, 2, 3, 4, 5))
    assert len(fam30) == 30 and len(held0) == 0

    fam0, held30 = get_cyclic_splits(())
    assert len(fam0) == 0 and len(held30) == 30

    for bad_offsets in ((0,), (6,), (True,)):
        with pytest.raises(ValueError):
            get_cyclic_splits(bad_offsets)  # type: ignore[arg-type]


def test_datasets_splits_and_depth3_8tuple() -> None:
    # Edge sizes and invalid arguments
    ds_empty = CompositionalDataset("atomic", n_samples=0, seed=0)
    assert len(ds_empty) == 0
    ds_one = CompositionalDataset("familiar", n_samples=1, seed=0)
    assert len(ds_one) == 1 and len(ds_one[0]) == 2

    with pytest.raises(ValueError):
        CompositionalDataset("unknown_split", n_samples=10, seed=0)
    for bad_seed in (True, -1, 1.5, "0"):
        with pytest.raises((TypeError, ValueError)):
            CompositionalDataset("atomic", n_samples=4, seed=bad_seed)  # type: ignore[arg-type]

    # atomic invariants
    ds_atom = CompositionalDataset("atomic", n_samples=128, seed=1, min_param_norm=0.25)
    assert torch.all(ds_atom.op2 == NONE_OP)
    assert torch.allclose(ds_atom.p2, torch.zeros((128, 4)))
    assert torch.all(ds_atom.p1.norm(dim=-1) >= 0.25 - 1e-6)

    # familiar / heldout / train_mixed invariants
    fam_pairs, held_pairs = get_cyclic_splits((1, 2, 3))
    fam_set, held_set = set(fam_pairs), set(held_pairs)

    ds_fam = CompositionalDataset("familiar", n_samples=128, seed=2)
    assert all((a, b) in fam_set for a, b in zip(ds_fam.op1.tolist(), ds_fam.op2.tolist()))
    assert torch.all(ds_fam.p1.norm(dim=-1) >= 0.25 - 1e-6)
    assert torch.all(ds_fam.p2.norm(dim=-1) >= 0.25 - 1e-6)

    ds_held = CompositionalDataset("heldout", n_samples=128, seed=2)
    assert all((a, b) in held_set for a, b in zip(ds_held.op1.tolist(), ds_held.op2.tolist()))

    ds_mix = CompositionalDataset("train_mixed", n_samples=200, seed=3, atomic_ratio=0.5)
    n_atom_obs = int((ds_mix.op2 == NONE_OP).sum().item())
    assert n_atom_obs == 100
    for a, b in zip(ds_mix.op1.tolist(), ds_mix.op2.tolist()):
        if b != NONE_OP:
            assert (a, b) in fam_set
            assert (a, b) not in held_set

    # depth3 8-tuple and composition correctness
    ds_d3 = CompositionalDataset("depth3", n_samples=64, seed=4)
    sample = ds_d3[0]
    assert isinstance(sample, tuple) and len(sample) == 8
    x0, o1, p1, o2, p2, o3, p3, y0 = sample
    assert x0.shape == (4,) and p1.shape == (4,) and y0.shape == (4,)
    assert len({int(o1.item()), int(o2.item()), int(o3.item())}) == 3
    assert all(0 <= int(o.item()) < NUM_ACTIVE_OPS for o in (o1, o2, o3))
    expected_y0 = apply_op(int(o3.item()), apply_op(int(o2.item()), apply_op(int(o1.item()), x0, p1), p2), p3)
    assert torch.allclose(y0, expected_y0, atol=1e-6)
    assert torch.all(ds_d3.p1.norm(dim=-1) >= 0.25 - 1e-6)
    assert torch.all(ds_d3.p2.norm(dim=-1) >= 0.25 - 1e-6)
    assert torch.all(ds_d3.p3.norm(dim=-1) >= 0.25 - 1e-6)


def test_make_dataloaders_determinism_seeds_0_to_4() -> None:
    cfg = copy.deepcopy(_load_cfg())
    cfg["data"]["n_train"] = 200
    cfg["data"]["n_eval"] = 64
    cfg["training"]["batch_size"] = 32

    for bad_seed in (True, "0", 1.2, -1):
        with pytest.raises((TypeError, ValueError)):
            make_dataloaders(bad_seed, cfg)  # type: ignore[arg-type]

    seed0_first = None
    for seed in range(5):
        torch.manual_seed(12345)
        state_before = torch.get_rng_state()
        loaders_a = make_dataloaders(seed, cfg)
        assert torch.equal(torch.get_rng_state(), state_before)

        assert set(loaders_a.keys()) == {"train_mixed", "atomic", "familiar", "heldout", "depth3"}

        # Perturb global RNG before second instantiation
        torch.manual_seed(987654 + seed)
        _ = torch.randn(32)
        loaders_b = make_dataloaders(seed, cfg)

        for split in loaders_a:
            ba_list = list(loaders_a[split])
            bb_list = list(loaders_b[split])
            assert len(ba_list) == len(bb_list)
            for ba, bb in zip(ba_list, bb_list):
                for ta, tb in zip(ba, bb):
                    assert torch.equal(ta, tb), f"Mismatch on seed={seed}, split={split}"

        if seed == 0:
            seed0_first = next(iter(loaders_a["atomic"]))[0]
        elif seed == 1:
            assert seed0_first is not None
            seed1_first = next(iter(loaders_a["atomic"]))[0]
            assert not torch.equal(seed0_first, seed1_first)


def test_algebraic_leakage_passes_and_catches_injected_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Positive checks across standard & shrink offsets and jac_eps sensitivities
    for offsets in ((1, 2, 3), (1, 2), (1,), (1, 2, 3, 4, 5)):
        res = verify_no_algebraic_leakage(familiar_offsets=offsets, n_probes=16, seed=0)
        assert res["passed"] is True
        assert res["leaked"] is False
        assert res["equivalent_pairs"] == []
        for k, v in res.items():
            if "diff" in k and isinstance(v, (int, float)):
                assert v > 0.0

    # Verify (scale, translate) vs (translate, scale) swapped J_x collision does not false-positive
    res_std = verify_no_algebraic_leakage(
        familiar_offsets=(1, 2, 3), n_probes=32, seed=0, atol=1e-3, jac_eps=1e-4
    )
    assert res_std["passed"] is True
    assert res_std["min_output_diff"] > 1e-2
    assert res_std["min_full_jacobian_diff"] > 1e-2
    assert len(res_std["jx_only_collisions"]) >= 1

    # Negative check 1: overly loose tolerance must trigger failure
    with pytest.raises(ValueError):
        verify_no_algebraic_leakage(familiar_offsets=(1, 2, 3), n_probes=8, atol=100.0)
    res_loose = verify_no_algebraic_leakage(
        familiar_offsets=(1, 2, 3), n_probes=8, atol=100.0, raise_on_leak=False
    )
    assert res_loose["passed"] is False and res_loose["leaked"] is True

    # Negative check 2: inject a familiar pair into held-out via monkeypatch
    orig_splits = data_mod.get_cyclic_splits

    def _leaky_splits(familiar_offsets=(1, 2, 3)):
        fam, held = orig_splits(familiar_offsets)
        return fam, [fam[0]] + held

    monkeypatch.setattr(data_mod, "get_cyclic_splits", _leaky_splits)
    with pytest.raises(ValueError):
        verify_no_algebraic_leakage(familiar_offsets=(1, 2, 3), n_probes=8, seed=0)


def test_oracle_script_cli_passes() -> None:
    proc = subprocess.run(
        [sys.executable, str(ORACLE_SCRIPT), "--n-eval-override", "512"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    out_lower = proc.stdout.lower()
    assert "leakage" in out_lower
    assert "determinis" in out_lower
    for kw in ("atomic", "familiar", "held", "depth"):
        assert kw in out_lower
    assert "r2=1.000000" in out_lower or "r2=0.999999" in out_lower

    bad_proc = subprocess.run(
        [sys.executable, str(ORACLE_SCRIPT), "--definitely-invalid-flag-xyz"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0
