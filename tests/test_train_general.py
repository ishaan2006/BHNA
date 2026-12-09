"""Unit and integration tests for Phase 1 General Cloud training & R4 calibration (F11, F12)."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from bhna.substrate import BHNASubstrate, NONE_OP, NUM_OP_CLASSES

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "bhna_v1.yaml"
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "01_train_general.py"

REQUIRED_SEED_JSON_KEYS = {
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
    "atomic_mse",
    "familiar_mse",
    "heldout_mse",
    "depth3_mse",
    "calibration_round",
    "gate_passed",
}


def _load_train_module():
    spec = importlib.util.spec_from_file_location("train_general_mod", TRAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_base_cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _encode_26d_local(x: torch.Tensor, op1: int, p1: torch.Tensor, op2: int, p2: torch.Tensor) -> torch.Tensor:
    b = x.shape[0]
    oh1 = torch.nn.functional.one_hot(torch.full((b,), op1, dtype=torch.long), num_classes=NUM_OP_CLASSES).to(x.dtype)
    oh2 = torch.nn.functional.one_hot(torch.full((b,), op2, dtype=torch.long), num_classes=NUM_OP_CLASSES).to(x.dtype)
    return torch.cat([x, oh1, p1, oh2, p2], dim=-1)


def _make_tiny_cfg(tmp_path: Path, epochs: int = 2) -> tuple[dict, Path]:
    cfg = _load_base_cfg()
    cfg["seeds"] = [0, 1]
    cfg["data"]["n_train"] = 128
    cfg["data"]["n_eval"] = 64
    cfg["training"]["batch_size"] = 32
    cfg["training"]["epochs"] = epochs
    cfg_path = tmp_path / "bhna_tiny.yaml"
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return cfg, cfg_path


def test_isolated_cli_execution_schema_and_phase3_reload_safety(tmp_path: Path) -> None:
    cfg_before_bytes = CONFIG_PATH.read_bytes()
    repo_ckpts_before = sorted(p.name for p in (REPO_ROOT / "checkpoints").iterdir())
    repo_results_before = sorted(p.name for p in (REPO_ROOT / "results").iterdir())

    _, tiny_cfg_path = _make_tiny_cfg(tmp_path, epochs=2)
    out_dir = tmp_path / "isolated_out"

    proc = subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(tiny_cfg_path),
            "--output-dir",
            str(out_dir),
            "--seeds",
            "0",
            "1",
            "--epochs",
            "2",
            "--no-calibrate",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[Phase 1 | Round 0]" in proc.stdout

    # Repo config and repo artifacts must remain untouched.
    assert CONFIG_PATH.read_bytes() == cfg_before_bytes
    assert sorted(p.name for p in (REPO_ROOT / "checkpoints").iterdir()) == repo_ckpts_before
    assert sorted(p.name for p in (REPO_ROOT / "results").iterdir()) == repo_results_before

    ckpt_dir = out_dir / "checkpoints"
    res_dir = out_dir / "results"
    assert (ckpt_dir / "phase1_general_seed0.pt").is_file()
    assert (ckpt_dir / "phase1_general_seed1.pt").is_file()
    assert (res_dir / "phase1_general_seed0.json").is_file()
    assert (res_dir / "phase1_general_seed1.json").is_file()
    assert (res_dir / "phase1_general_summary.json").is_file()

    for seed in (0, 1):
        with (res_dir / f"phase1_general_seed{seed}.json").open("r", encoding="utf-8") as f:
            rec = json.load(f)
        assert set(rec.keys()) == REQUIRED_SEED_JSON_KEYS
        assert rec["experiment_id"] == "bhna_v1_phase1_general"
        assert rec["seed"] == seed
        assert rec["mean_iia"] is None
        assert rec["active_params"] == 43524
        assert rec["total_params"] == 151110
        assert rec["active_flops"] == 85760
        assert rec["checkpoint_path"] == f"checkpoints/phase1_general_seed{seed}.pt"
        assert rec["calibration_round"] == 0
        assert isinstance(rec["gate_passed"], bool)
        for metric in (
            "atomic_r2",
            "familiar_r2",
            "heldout_r2",
            "depth3_r2",
            "atomic_mse",
            "familiar_mse",
            "heldout_mse",
            "depth3_mse",
        ):
            assert isinstance(rec[metric], float) and np.isfinite(rec[metric])

    with (res_dir / "phase1_general_summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["seeds"] == [0, 1]
    assert len(summary["per_seed"]) == 2
    assert "atomic_r2_mean" in summary["aggregate"]
    assert "depth3_r2_mean" in summary["aggregate"]

    # Reload checkpoint and verify Phase 3 5-step AdamW(weight_decay=0.0) bit-identical safety.
    ckpt = torch.load(ckpt_dir / "phase1_general_seed0.pt", map_location="cpu", weights_only=False)
    assert ckpt["frozen_phase1"] is True
    assert ckpt["seed"] == 0
    assert ckpt["active_params"] == 43524
    assert ckpt["total_params"] == 151110
    assert ckpt["active_flops"] == 85760

    model = BHNASubstrate(ckpt["config"])
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.freeze_phase1()

    s_start, s_end = ckpt["config"]["slices"]["S1_priv"]
    ga_end = ckpt["config"]["slices"]["general_active"][1]
    s1_mask = model.get_slice_mask(s_start, s_end)
    model.set_trainable_mask(s1_mask)
    eval_mask = (model.get_general_mask() + s1_mask).clamp(max=1.0)

    snap = {
        "W1": [l.W1.detach().clone() for l in model.layers],
        "b1": [l.b1.detach().clone() for l in model.layers],
        "W2": [l.W2.detach().clone() for l in model.layers],
        "stem_w": model.input_stem.weight.detach().clone(),
        "stem_b": model.input_stem.bias.detach().clone(),
        "readout_w": model.readout.weight.detach().clone(),
        "readout_b": model.readout.bias.detach().clone(),
        "norms": [(l.norm.weight.detach().clone(), l.norm.bias.detach().clone()) for l in model.layers],
        "V": [p.detach().clone() for p in model.V_FFN.parameters()],
        "H": [p.detach().clone() for p in model.H_FFN.parameters()],
        "aV": model.alpha_V.detach().clone(),
        "aH": model.alpha_H.detach().clone(),
    }

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    torch.manual_seed(123)
    for _ in range(5):
        x_enc = _encode_26d_local(torch.randn(16, 4), 0, torch.randn(16, 4), NONE_OP, torch.zeros(16, 4))
        target = torch.randn(16, 4)
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x_enc, mask=eval_mask), target)
        loss.backward()
        opt.step()

    assert torch.allclose(model.input_stem.weight, snap["stem_w"], rtol=0.0, atol=0.0)
    assert torch.allclose(model.input_stem.bias, snap["stem_b"], rtol=0.0, atol=0.0)
    assert torch.allclose(model.readout.weight, snap["readout_w"], rtol=0.0, atol=0.0)
    assert torch.allclose(model.readout.bias, snap["readout_b"], rtol=0.0, atol=0.0)
    for p_now, p_old in zip(model.V_FFN.parameters(), snap["V"]):
        assert torch.allclose(p_now, p_old, rtol=0.0, atol=0.0)
    for p_now, p_old in zip(model.H_FFN.parameters(), snap["H"]):
        assert torch.allclose(p_now, p_old, rtol=0.0, atol=0.0)
    assert torch.allclose(model.alpha_V, snap["aV"], rtol=0.0, atol=0.0)
    assert torch.allclose(model.alpha_H, snap["aH"], rtol=0.0, atol=0.0)
    for i, layer in enumerate(model.layers):
        nw, nb = snap["norms"][i]
        assert torch.allclose(layer.norm.weight, nw, rtol=0.0, atol=0.0)
        assert torch.allclose(layer.norm.bias, nb, rtol=0.0, atol=0.0)
        assert torch.allclose(layer.W1[:ga_end], snap["W1"][i][:ga_end], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.b1[:ga_end], snap["b1"][i][:ga_end], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.W2[:, :ga_end], snap["W2"][i][:, :ga_end], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.W1[s_end:], snap["W1"][i][s_end:], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.b1[s_end:], snap["b1"][i][s_end:], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.W2[:, s_end:], snap["W2"][i][:, s_end:], rtol=0.0, atol=0.0)
        assert not torch.allclose(layer.W1[s_start:s_end], snap["W1"][i][s_start:s_end], rtol=0.0, atol=0.0)


def test_inactive_slots_untouched_and_training_deterministic(tmp_path: Path) -> None:
    mod = _load_train_module()
    cfg, _ = _make_tiny_cfg(tmp_path, epochs=3)
    seed = 2

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    init_model = BHNASubstrate(cfg)
    ga_end = cfg["slices"]["general_active"][1]
    init_w1 = [l.W1.detach().clone() for l in init_model.layers]
    init_b1 = [l.b1.detach().clone() for l in init_model.layers]
    init_w2 = [l.W2.detach().clone() for l in init_model.layers]

    ckpt_dir_a = tmp_path / "run_a" / "checkpoints"
    ckpt_dir_b = tmp_path / "run_b" / "checkpoints"
    rec_a = mod.train_and_eval_seed(seed, cfg, ckpt_dir_a, tmp_path / "run_a", calibration_round=0)
    rec_b = mod.train_and_eval_seed(seed, cfg, ckpt_dir_b, tmp_path / "run_b", calibration_round=0)

    assert rec_a["atomic_r2"] == pytest.approx(rec_b["atomic_r2"], abs=0.0)
    assert rec_a["familiar_r2"] == pytest.approx(rec_b["familiar_r2"], abs=0.0)
    assert rec_a["heldout_r2"] == pytest.approx(rec_b["heldout_r2"], abs=0.0)
    assert rec_a["depth3_r2"] == pytest.approx(rec_b["depth3_r2"], abs=0.0)

    ckpt_a = torch.load(ckpt_dir_a / f"phase1_general_seed{seed}.pt", map_location="cpu", weights_only=False)
    ckpt_b = torch.load(ckpt_dir_b / f"phase1_general_seed{seed}.pt", map_location="cpu", weights_only=False)
    for k in ckpt_a["model_state_dict"]:
        assert torch.equal(ckpt_a["model_state_dict"][k], ckpt_b["model_state_dict"][k])

    trained_model = BHNASubstrate(cfg)
    trained_model.load_state_dict(ckpt_a["model_state_dict"], strict=True)
    for i, layer in enumerate(trained_model.layers):
        # Active general slice MUST update during Phase 1.
        assert not torch.allclose(layer.W1[:ga_end], init_w1[i][:ga_end], rtol=0.0, atol=0.0)
        assert not torch.allclose(layer.b1[:ga_end], init_b1[i][:ga_end], rtol=0.0, atol=0.0)
        assert not torch.allclose(layer.W2[:, :ga_end], init_w2[i][:, :ga_end], rtol=0.0, atol=0.0)
        # Inactive specialist & domain slots MUST remain bit-identical.
        assert torch.allclose(layer.W1[ga_end:], init_w1[i][ga_end:], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.b1[ga_end:], init_b1[i][ga_end:], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.W2[:, ga_end:], init_w2[i][:, ga_end:], rtol=0.0, atol=0.0)


def test_r4_calibration_logic_proportional_expansion_and_round_cap(tmp_path: Path) -> None:
    mod = _load_train_module()
    cfg = mod.recompute_proportional_slices(_load_base_cfg(), 160)
    cfg["model"]["d_model"] = 64
    cfg["model"]["num_layers"] = 2
    cfg["training"]["epochs"] = 40
    cfg["data"]["familiar_offsets"] = [1, 2, 3]
    cfg["data"]["heldout_offsets"] = [4, 5]

    # 1. Proportional expansion invariant check.
    expanded = mod.recompute_proportional_slices(cfg, 256)
    m = expanded["model"]
    s = expanded["slices"]
    assert m["d_substrate"] == 256 + 352 == 608
    assert m["total_neuron_budget"] == 608 + 128 == 736
    assert s["general_active"] == [0, 256]
    leaf_keys = [
        "U",
        "G1",
        "G2",
        "S1_priv",
        "S2_priv",
        "S3_priv",
        "S4_priv",
        "S5_priv",
        "S6_priv",
        "D_lin_priv",
        "D_vec_priv",
    ]
    cursor = 0
    for key in leaf_keys:
        start, end = s[key]
        assert start == cursor and end > start
        cursor = end
    assert cursor == m["d_substrate"]
    for k in range(1, 7):
        assert s[f"S{k}_priv"][1] - s[f"S{k}_priv"][0] == 40
    assert s["D_lin_priv"][1] - s["D_lin_priv"][0] == 56
    assert s["D_vec_priv"][1] - s["D_vec_priv"][0] == 56

    # 2. Heldout too high shrinks offsets without adding L2 normalize or 7th op.
    high_heldout_eval = {
        "underfit": False,
        "heldout_too_high": True,
        "gate_passed": False,
    }
    cfg1, actions1, ustep1, changed1 = mod.apply_calibration_step(cfg, high_heldout_eval, 0)
    assert changed1 and ustep1 == 0
    assert cfg1["data"]["familiar_offsets"] == [1, 2]
    assert cfg1["data"]["heldout_offsets"] == [3, 4, 5]
    assert len(cfg1["data"]["ops"]) == 6
    assert cfg1["gates"]["allow_l2_normalize"] is False
    assert cfg1["gates"]["allow_seventh_op"] is False
    assert any("familiar_offsets" in a for a in actions1)

    cfg2, _, _, changed2 = mod.apply_calibration_step(cfg1, high_heldout_eval, 0)
    assert changed2
    assert cfg2["data"]["familiar_offsets"] == [1]
    assert cfg2["data"]["heldout_offsets"] == [2, 3, 4, 5]

    cfg3, actions3, _, changed3 = mod.apply_calibration_step(cfg2, high_heldout_eval, 0)
    assert changed3 is False
    assert cfg3["data"]["familiar_offsets"] == [1]
    assert any("already minimal" in a for a in actions3)

    # 3. Progressive underfit steps 0 -> 1 -> 2 -> 3.
    underfit_eval = {"underfit": True, "heldout_too_high": False, "gate_passed": False}
    u1, _, step1, ch1 = mod.apply_calibration_step(cfg, underfit_eval, 0)
    assert ch1 and step1 == 1 and u1["model"]["d_model"] == 96 and u1["training"]["epochs"] == 60
    u2, _, step2, ch2 = mod.apply_calibration_step(u1, underfit_eval, step1)
    assert ch2 and step2 == 2 and u2["slices"]["general_active"] == [0, 256] and u2["model"]["d_substrate"] == 608 and u2["model"]["num_layers"] == 3
    u3, _, step3, ch3 = mod.apply_calibration_step(u2, underfit_eval, step2)
    assert ch3 and step3 == 3 and u3["model"]["d_model"] == 128 and u3["training"]["epochs"] == 80

    # 4. End-to-end max 3 calibration rounds cap on tiny failing run (isolated in tmp_path).
    tiny_cfg, tiny_cfg_path = _make_tiny_cfg(tmp_path, epochs=1)
    tiny_cfg = mod.recompute_proportional_slices(tiny_cfg, 160)
    tiny_cfg["model"]["d_model"] = 64
    tiny_cfg["model"]["num_layers"] = 2
    tiny_cfg["data"]["familiar_offsets"] = [1, 2, 3]
    tiny_cfg["data"]["heldout_offsets"] = [4, 5]
    tiny_cfg["data"]["n_train"] = 64
    tiny_cfg["data"]["n_eval"] = 32
    tiny_cfg["seeds"] = [0]
    with tiny_cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(tiny_cfg, f, sort_keys=False)

    summary = mod.run_phase1(
        cfg=tiny_cfg,
        config_path=tiny_cfg_path,
        output_dir=None,
        max_calibration_rounds_override=3,
    )
    assert summary["calibration_round"] == 3
    assert len(summary["calibration_history"]) == 4  # rounds 0, 1, 2, 3
    assert summary["gate_passed"] is False

    # Verify synced tiny_cfg_path kept all structural invariants and did not add L2 normalize.
    synced = mod.load_config(tiny_cfg_path)
    assert synced["model"]["d_substrate"] == synced["slices"]["general_active"][1] + 352
    assert synced["model"]["total_neuron_budget"] == synced["model"]["d_substrate"] + 128
    assert len(synced["data"]["ops"]) == 6
    assert synced["gates"]["allow_l2_normalize"] is False
    assert synced["gates"]["allow_seventh_op"] is False
