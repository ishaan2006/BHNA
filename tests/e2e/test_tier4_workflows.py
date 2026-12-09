"""Tier 4 real-world end-to-end application workflow tests (6 scenarios matching TEST_INFRA.md)."""

from __future__ import annotations

import copy
import hashlib
import shutil
import statistics
import subprocess
from pathlib import Path

import pytest

from e2e_helpers import (
    compute_mse,
    compute_r2,
    extract_state_dict,
    general_end,
    load_strict_json,
    load_yaml_config,
    slice_bounds,
    validate_budget_and_slices,
)

pytestmark = pytest.mark.tier4


def test_t4_w1_stage1_benchmark_determinism_leakage_and_oracle_workflow(
    bhna_root: Path, bhna_config: dict, python_bin: str
) -> None:
    """Scenario 1: Config -> 26-dim encoding -> deterministic loaders (0..4) -> leakage -> Oracle CLI >= 0.999999."""
    import torch
    from bhna.data import (
        IN_DIM,
        NUM_ACTIVE_OPS,
        make_dataloaders,
        verify_no_algebraic_leakage,
    )

    assert IN_DIM == 26 and NUM_ACTIVE_OPS == 6
    fam_offsets = tuple(int(d) for d in bhna_config["data"]["familiar_offsets"])

    small_cfg = copy.deepcopy(bhna_config)
    small_cfg["data"]["n_train"] = 128
    small_cfg["data"]["n_eval"] = 64
    small_cfg["training"]["batch_size"] = 32

    for seed in bhna_config["seeds"]:
        la = make_dataloaders(seed, small_cfg)
        lb = make_dataloaders(seed, small_cfg)
        for split in ("train_mixed", "atomic", "familiar", "heldout", "depth3"):
            for ba, bb in zip(la[split], lb[split]):
                for ta, tb in zip(ba, bb):
                    assert torch.equal(ta, tb)

    leak_res = verify_no_algebraic_leakage(familiar_offsets=fam_offsets, n_probes=32, seed=0)
    assert isinstance(leak_res, dict)

    proc = subprocess.run(
        [python_bin, str(bhna_root / "scripts" / "00_oracle_and_verify.py")],
        cwd=str(bhna_root),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"Oracle script failed:\n{proc.stdout}\n{proc.stderr}"


def test_t4_w2_full_5seed_phase1_artifact_and_r4_gate_audit(
    bhna_root: Path,
    bhna_config: dict,
    checkpoints_dir: Path,
    results_dir: Path,
) -> None:
    """Scenario 2: Full read-only audit across configs/bhna_v1.yaml, 5 checkpoints, 5 JSONs & R4 gate compliance."""
    import torch
    from bhna.substrate import BHNASubstrate

    validate_budget_and_slices(bhna_config)

    ref_model = BHNASubstrate(bhna_config)
    gmask = ref_model.get_general_mask()
    exp_active, exp_total = ref_model.count_params(gmask)
    exp_flops = ref_model.count_active_flops(gmask)

    records = []
    for seed in bhna_config["seeds"]:
        ckpt_path = checkpoints_dir / f"phase1_general_seed{seed}.pt"
        json_path = results_dir / f"phase1_general_seed{seed}.json"
        assert ckpt_path.is_file() and json_path.is_file()

        sd = extract_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
        model = BHNASubstrate(bhna_config)
        model.load_state_dict(sd, strict=True)

        rec = load_strict_json(json_path)
        assert rec["experiment_id"] == bhna_config["experiment_id"]
        assert int(rec["seed"]) == int(seed)
        assert int(rec["active_params"]) == int(exp_active)
        assert int(rec["total_params"]) == int(exp_total)
        assert int(rec["active_flops"]) == int(exp_flops)
        assert rec["mean_iia"] is None
        ckpt_ref = Path(rec["checkpoint_path"])
        assert (ckpt_ref if ckpt_ref.is_absolute() else bhna_root / ckpt_ref).resolve() == ckpt_path.resolve()
        assert 0 <= int(rec["calibration_round"]) <= 3
        records.append(rec)

    mean_atomic = statistics.mean(float(r["atomic_r2"]) for r in records)
    mean_fam = statistics.mean(float(r["familiar_r2"]) for r in records)
    mean_held = statistics.mean(float(r["heldout_r2"]) for r in records)
    gates = bhna_config["gates"]

    assert mean_atomic >= float(gates["atomic_r2_min"])
    assert mean_fam >= float(gates["familiar_r2_min"])
    assert mean_held <= float(gates["heldout_r2_max"])


def test_t4_w3_reloaded_checkpoints_phase3_multi_specialist_safety_workflow(
    checkpoints_dir: Path, bhna_config: dict
) -> None:
    """Scenario 3: Reload saved Phase 1 checkpoints -> freeze -> sequential S1/S3/S6/D_lin 5-step AdamW safety."""
    import torch
    from bhna.data import NONE_OP, encode_sample
    from bhna.substrate import BHNASubstrate

    bounds = slice_bounds(bhna_config)
    ga_end = general_end(bhna_config)
    target_slices = ("S1_priv", "S3_priv", "S6_priv", "D_lin_priv")

    for seed in bhna_config["seeds"]:
        sd = extract_state_dict(
            torch.load(checkpoints_dir / f"phase1_general_seed{seed}.pt", map_location="cpu", weights_only=False)
        )
        model = BHNASubstrate(bhna_config)
        model.load_state_dict(sd, strict=True)
        model.freeze_phase1()

        for slice_idx, slice_name in enumerate(target_slices):
            s_start, s_end = bounds[slice_name]
            s_mask = model.get_slice_mask(s_start, s_end)
            model.set_trainable_mask(s_mask)

            w1_snap = [l.W1.detach().clone() for l in model.layers]
            b1_snap = [l.b1.detach().clone() for l in model.layers]
            w2_snap = [l.W2.detach().clone() for l in model.layers]
            stem_snap = (model.input_stem.weight.detach().clone(), model.input_stem.bias.detach().clone())
            norm_snap = [(l.norm.weight.detach().clone(), l.norm.bias.detach().clone()) for l in model.layers]
            v_snap = [p.detach().clone() for p in model.V_FFN.parameters()]
            h_snap = [p.detach().clone() for p in model.H_FFN.parameters()]

            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
            eval_mask = (model.get_general_mask() + s_mask).clamp(max=1.0)
            torch.manual_seed(1000 + seed * 10 + slice_idx)
            for _ in range(5):
                x_enc = encode_sample(
                    torch.randn(16, 4),
                    torch.full((16,), slice_idx % 6, dtype=torch.long),
                    torch.randn(16, 4),
                    torch.full((16,), NONE_OP, dtype=torch.long),
                    torch.zeros(16, 4),
                )
                opt.zero_grad()
                loss = torch.mean((model(x_enc, mask=eval_mask) - torch.randn(16, 4)) ** 2)
                loss.backward()
                opt.step()

            assert torch.allclose(model.input_stem.weight, stem_snap[0], rtol=0.0, atol=0.0)
            assert torch.allclose(model.input_stem.bias, stem_snap[1], rtol=0.0, atol=0.0)
            for p_now, p_old in zip(model.V_FFN.parameters(), v_snap):
                assert torch.allclose(p_now, p_old, rtol=0.0, atol=0.0)
            for p_now, p_old in zip(model.H_FFN.parameters(), h_snap):
                assert torch.allclose(p_now, p_old, rtol=0.0, atol=0.0)

            for i, layer in enumerate(model.layers):
                assert torch.allclose(layer.norm.weight, norm_snap[i][0], rtol=0.0, atol=0.0)
                assert torch.allclose(layer.norm.bias, norm_snap[i][1], rtol=0.0, atol=0.0)
                # General slice [0:ga_end] & non-active slices untouched
                assert torch.allclose(layer.W1[:ga_end], w1_snap[i][:ga_end], rtol=0.0, atol=0.0)
                assert torch.allclose(layer.b1[:ga_end], b1_snap[i][:ga_end], rtol=0.0, atol=0.0)
                assert torch.allclose(layer.W2[:, :ga_end], w2_snap[i][:, :ga_end], rtol=0.0, atol=0.0)
                assert torch.allclose(layer.W1[ga_end:s_start], w1_snap[i][ga_end:s_start], rtol=0.0, atol=0.0)
                if s_end < layer.W1.shape[0]:
                    assert torch.allclose(layer.W1[s_end:], w1_snap[i][s_end:], rtol=0.0, atol=0.0)
                # Active slice actually updated
                assert not torch.allclose(layer.W1[s_start:s_end], w1_snap[i][s_start:s_end], rtol=0.0, atol=0.0)


def test_t4_w4_reloaded_checkpoints_independent_split_and_depth3_reevaluation(
    checkpoints_dir: Path, results_dir: Path, bhna_config: dict
) -> None:
    """Scenario 4: Independent eval across all 5 seeds matching JSON metrics and Phase 1 gates."""
    import torch
    from bhna.data import make_dataloaders
    from bhna.substrate import BHNASubstrate

    atomic_r2s, familiar_r2s, heldout_r2s = [], [], []
    all_passed = True

    for seed in bhna_config["seeds"]:
        sd = extract_state_dict(
            torch.load(checkpoints_dir / f"phase1_general_seed{seed}.pt", map_location="cpu", weights_only=False)
        )
        model = BHNASubstrate(bhna_config)
        model.load_state_dict(sd, strict=True)
        model.eval()
        gmask = model.get_general_mask()

        loaders = make_dataloaders(seed, bhna_config)
        reported = load_strict_json(results_dir / f"phase1_general_seed{seed}.json")
        if not bool(reported.get("gate_passed", True)):
            all_passed = False

        for split, acc_list in (("atomic", atomic_r2s), ("familiar", familiar_r2s), ("heldout", heldout_r2s)):
            preds, targets = [], []
            with torch.no_grad():
                for x_enc, y in loaders[split]:
                    preds.append(model(x_enc, mask=gmask))
                    targets.append(y)
            p_all, t_all = torch.cat(preds), torch.cat(targets)
            r2_val = compute_r2(p_all, t_all)
            mse_val = compute_mse(p_all, t_all)
            assert r2_val == pytest.approx(float(reported[f"{split}_r2"]), abs=1e-4)
            if f"{split}_mse" in reported:
                assert mse_val == pytest.approx(float(reported[f"{split}_mse"]), abs=1e-4)
            acc_list.append(r2_val)

        d3_preds, d3_targets = [], []
        with torch.no_grad():
            for x, op1, p1, op2, p2, op3, p3, y in loaders["depth3"]:
                d3_preds.append(model.forward_autoregressive_depth3(x, op1, p1, op2, p2, op3, p3, mask=gmask))
                d3_targets.append(y)
        d3_r2 = compute_r2(torch.cat(d3_preds), torch.cat(d3_targets))
        assert d3_r2 == pytest.approx(float(reported["depth3_r2"]), abs=1e-4)

    if all_passed:
        gates = bhna_config["gates"]
        assert statistics.mean(atomic_r2s) >= float(gates["atomic_r2_min"])
        assert statistics.mean(familiar_r2s) >= float(gates["familiar_r2_min"])
        assert statistics.mean(heldout_r2s) <= float(gates["heldout_r2_max"])


def test_t4_w5_isolated_cli_micro_training_smoke_workflow(
    tmp_path: Path,
    bhna_root: Path,
    config_path: Path,
    bhna_config: dict,
    checkpoints_dir: Path,
    results_dir: Path,
    python_bin: str,
) -> None:
    """Scenario 5: Isolated CLI micro-training smoke run in tmp_path without mutating repo artifacts."""
    import os
    import torch
    import yaml
    from bhna.substrate import BHNASubstrate

    cfg_sha_before = hashlib.sha256(config_path.read_bytes()).hexdigest()
    ckpts_before = {p.name: p.stat().st_mtime_ns for p in checkpoints_dir.iterdir()}
    res_before = {p.name: p.stat().st_mtime_ns for p in results_dir.iterdir()}

    (tmp_path / "configs").mkdir()
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "scripts").mkdir()

    smoke_cfg = copy.deepcopy(bhna_config)
    smoke_cfg["seeds"] = [0]
    smoke_cfg["data"]["n_train"] = 512
    smoke_cfg["data"]["n_eval"] = 128
    smoke_cfg["training"]["epochs"] = 1
    smoke_cfg["training"]["batch_size"] = 64
    smoke_cfg["training"]["checkpoint_dir"] = "checkpoints"
    smoke_cfg["training"]["results_dir"] = "results"

    tmp_cfg_path = tmp_path / "configs" / "bhna_v1.yaml"
    tmp_cfg_path.write_text(yaml.safe_dump(smoke_cfg, sort_keys=False), encoding="utf-8")

    src_script = bhna_root / "scripts" / "01_train_general.py"
    tmp_script = tmp_path / "scripts" / "01_train_general.py"
    shutil.copy2(src_script, tmp_script)

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{bhna_root}:{existing_pp}" if existing_pp else str(bhna_root)

    cmd = [python_bin, str(tmp_script), "--config", str(tmp_cfg_path)]

    proc = subprocess.run(
        cmd,
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"Smoke training failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    smoke_ckpt = tmp_path / "checkpoints" / "phase1_general_seed0.pt"
    smoke_json = tmp_path / "results" / "phase1_general_seed0.json"
    assert smoke_ckpt.is_file(), f"Missing smoke checkpoint {smoke_ckpt}"
    assert smoke_json.is_file(), f"Missing smoke JSON {smoke_json}"

    rec = load_strict_json(smoke_json)
    for key in (
        "experiment_id",
        "seed",
        "active_params",
        "total_params",
        "active_flops",
        "atomic_r2",
        "familiar_r2",
        "heldout_r2",
        "depth3_r2",
        "mean_iia",
        "checkpoint_path",
    ):
        assert key in rec
    assert rec["mean_iia"] is None

    loaded_cfg = load_yaml_config(tmp_cfg_path)
    sub = BHNASubstrate(loaded_cfg)
    sd = extract_state_dict(torch.load(smoke_ckpt, map_location="cpu", weights_only=False))
    sub.load_state_dict(sd, strict=True)

    # Verify 01_train_general.py leaves inactive slices [ga_end:d_substrate] bit-identical across epochs
    inv_subs = []
    inv_cfgs = []
    for epochs in (1, 2):
        run_dir = tmp_path / f"inv_{epochs}ep"
        (run_dir / "configs").mkdir(parents=True)
        (run_dir / "checkpoints").mkdir()
        (run_dir / "results").mkdir()
        (run_dir / "scripts").mkdir()

        inv_cfg = copy.deepcopy(bhna_config)
        inv_cfg["seeds"] = [0]
        inv_cfg["data"]["n_train"] = 512
        inv_cfg["data"]["n_eval"] = 128
        inv_cfg["training"]["epochs"] = epochs
        inv_cfg["training"]["batch_size"] = 64
        inv_cfg["training"]["checkpoint_dir"] = "checkpoints"
        inv_cfg["training"]["results_dir"] = "results"
        # Relax gates for this micro-run so auto-calibration does not override epochs/dims
        inv_cfg["gates"]["atomic_r2_min"] = -10.0
        inv_cfg["gates"]["familiar_r2_min"] = -10.0
        inv_cfg["gates"]["heldout_r2_max"] = 10.0
        inv_cfg["gates"]["atomic_mse_max"] = 1e9
        inv_cfg["gates"]["familiar_mse_max"] = 1e9
        inv_cfg["gates"]["max_calibration_rounds"] = 0

        inv_cfg_path = run_dir / "configs" / "bhna_v1.yaml"
        inv_cfg_path.write_text(yaml.safe_dump(inv_cfg, sort_keys=False), encoding="utf-8")
        inv_script = run_dir / "scripts" / "01_train_general.py"
        shutil.copy2(src_script, inv_script)

        inv_cmd = [python_bin, str(inv_script), "--config", str(inv_cfg_path)]
        inv_proc = subprocess.run(
            inv_cmd,
            cwd=str(run_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert inv_proc.returncode == 0, (
            f"Invariance {epochs}-epoch run failed:\nSTDOUT:\n{inv_proc.stdout}\nSTDERR:\n{inv_proc.stderr}"
        )

        loaded_inv_cfg = load_yaml_config(inv_cfg_path)
        inv_sub = BHNASubstrate(loaded_inv_cfg)
        inv_sd = extract_state_dict(
            torch.load(
                run_dir / "checkpoints" / "phase1_general_seed0.pt",
                map_location="cpu",
                weights_only=False,
            )
        )
        inv_sub.load_state_dict(inv_sd, strict=True)
        inv_cfgs.append(loaded_inv_cfg)
        inv_subs.append(inv_sub)

    sub_1ep, sub_2ep = inv_subs
    ga_end = general_end(inv_cfgs[0])
    assert ga_end == general_end(inv_cfgs[1])
    assert len(sub_1ep.layers) == len(sub_2ep.layers)

    active_changed = any(
        not torch.allclose(l1.W1[:ga_end], l2.W1[:ga_end], rtol=0.0, atol=0.0)
        for l1, l2 in zip(sub_1ep.layers, sub_2ep.layers)
    )
    assert active_changed, "Expected active general slice [0:ga_end] to update between epoch 1 and epoch 2"

    for idx, (l1, l2) in enumerate(zip(sub_1ep.layers, sub_2ep.layers)):
        assert torch.allclose(l1.W1[ga_end:], l2.W1[ga_end:], rtol=0.0, atol=0.0), (
            f"Layer {idx} inactive W1[ga_end:] mutated during Phase 1 training (weight_decay leak?)"
        )
        assert torch.allclose(l1.b1[ga_end:], l2.b1[ga_end:], rtol=0.0, atol=0.0), (
            f"Layer {idx} inactive b1[ga_end:] mutated during Phase 1 training"
        )
        assert torch.allclose(l1.W2[:, ga_end:], l2.W2[:, ga_end:], rtol=0.0, atol=0.0), (
            f"Layer {idx} inactive W2[:, ga_end:] mutated during Phase 1 training (weight_decay leak?)"
        )

    for p1, p2 in zip(sub_1ep.V_FFN.parameters(), sub_2ep.V_FFN.parameters()):
        assert torch.allclose(p1, p2, rtol=0.0, atol=0.0)
    for p1, p2 in zip(sub_1ep.H_FFN.parameters(), sub_2ep.H_FFN.parameters()):
        assert torch.allclose(p1, p2, rtol=0.0, atol=0.0)
    assert float(sub_1ep.alpha_V) == float(sub_2ep.alpha_V) == 0.0
    assert float(sub_1ep.alpha_H) == float(sub_2ep.alpha_H) == 0.0

    # Assert repo files remained completely untouched
    assert hashlib.sha256(config_path.read_bytes()).hexdigest() == cfg_sha_before
    assert {p.name: p.stat().st_mtime_ns for p in checkpoints_dir.iterdir()} == ckpts_before
    assert {p.name: p.stat().st_mtime_ns for p in results_dir.iterdir()} == res_before


def test_t4_w6_r4_calibration_guardrails_reserve_invariance_and_cyclic_shrinks(
    bhna_config: dict,
) -> None:
    """Scenario 6: R4 guardrails: no 7th op, zero-gated V_FFN/H_FFN invariance, proportional expansion, shrinks."""
    import torch
    from bhna.data import (
        IN_DIM,
        NUM_ACTIVE_OPS,
        OP_NAMES,
        apply_op,
        get_cyclic_splits,
        make_dataloaders,
        verify_no_algebraic_leakage,
    )
    from bhna.substrate import BHNASubstrate

    assert NUM_ACTIVE_OPS == 6 and IN_DIM == 26
    assert not any("norm" in op.lower() for op in OP_NAMES)

    model = BHNASubstrate(bhna_config)
    gmask = model.get_general_mask()
    x_enc = torch.randn(8, 26)
    y0 = model(x_enc, mask=gmask).detach().clone()
    with torch.no_grad():
        for p in list(model.V_FFN.parameters()) + list(model.H_FFN.parameters()):
            p.add_(4.2)
    y1 = model(x_enc, mask=gmask)
    assert torch.allclose(y0, y1, rtol=0.0, atol=0.0)
    y1.pow(2).sum().backward()
    for p in list(model.V_FFN.parameters()) + list(model.H_FFN.parameters()):
        assert p.grad is None or torch.all(p.grad == 0.0)

    # Proportional expansion check: W_G=256 -> d_substrate=608
    exp_cfg = copy.deepcopy(bhna_config)
    exp_cfg["model"]["d_substrate"] = 608
    exp_cfg["model"]["total_neuron_budget"] = 736
    exp_cfg["slices"]["G2"] = [112, 256]
    exp_cfg["slices"]["general_active"] = [0, 256]
    cur = 256
    for i in range(1, 7):
        exp_cfg["slices"][f"S{i}_priv"] = [cur, cur + 40]
        cur += 40
    exp_cfg["slices"]["D_lin_priv"] = [cur, cur + 56]
    exp_cfg["slices"]["D_vec_priv"] = [cur + 56, cur + 112]
    validate_budget_and_slices(exp_cfg)

    # Both R4 shrink levels pass leakage + Oracle R^2 >= 0.999999
    for offsets, counts in (((1, 2), (12, 18)), ((1,), (6, 24))):
        fam, held = get_cyclic_splits(offsets)
        assert (len(fam), len(held)) == counts
        verify_no_algebraic_leakage(familiar_offsets=offsets, n_probes=16, seed=0)

        scfg = copy.deepcopy(bhna_config)
        scfg["data"]["n_train"] = 64
        scfg["data"]["n_eval"] = 64
        scfg["training"]["batch_size"] = 32
        scfg["data"]["familiar_offsets"] = list(offsets)
        scfg["data"]["heldout_offsets"] = [d for d in (1, 2, 3, 4, 5) if d not in offsets]
        loaders = make_dataloaders(0, scfg)
        for split in ("familiar", "heldout"):
            preds, targets = [], []
            for batch_x, batch_y in loaders[split]:
                x, p1, p2 = batch_x[:, 0:4], batch_x[:, 11:15], batch_x[:, 22:26]
                op1, op2 = batch_x[:, 4:11].argmax(-1), batch_x[:, 15:22].argmax(-1)
                preds.append(
                    torch.stack([apply_op(int(op2[i]), apply_op(int(op1[i]), x[i], p1[i]), p2[i]) for i in range(len(x))])
                )
                targets.append(batch_y)
            assert compute_r2(torch.cat(preds), torch.cat(targets)) >= 0.999999
