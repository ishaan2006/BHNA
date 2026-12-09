"""Tier 2 boundary, edge-case, and negative tests for F8-F12."""

from __future__ import annotations

import copy
import math
import statistics
import subprocess
from pathlib import Path

import pytest

from e2e_helpers import extract_state_dict, general_end, load_strict_json, slice_bounds

pytestmark = pytest.mark.tier2


# ---------------------------------------------------------------------------
# F8: MaskedFFNLayer & grad hook boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f8_01_zero_active_mask_returns_exact_residual() -> None:
    import torch
    from bhna.substrate import MaskedFFNLayer

    torch.manual_seed(0)
    layer = MaskedFFNLayer(64, 512, activation="gelu")
    z = torch.randn(10, 64)
    zero_mask = torch.zeros(512)
    out, acts = layer(z, zero_mask, return_acts=True)
    assert torch.allclose(out, z, rtol=0.0, atol=0.0)
    assert torch.all(acts == 0.0)


def test_t2_f8_02_zero_trainable_mask_blocks_ffn_grads_preserves_skip_grad() -> None:
    import torch
    from bhna.substrate import MaskedFFNLayer

    torch.manual_seed(1)
    layer = MaskedFFNLayer(64, 512, activation="gelu")
    layer.trainable_mask.zero_()
    z = torch.randn(8, 64, requires_grad=True)
    out = layer(z, torch.ones(512))
    out.pow(2).sum().backward()

    assert torch.all(layer.W1.grad == 0.0)
    assert torch.all(layer.b1.grad == 0.0)
    assert torch.all(layer.W2.grad == 0.0)
    assert z.grad is not None and z.grad.abs().sum().item() > 0.0


def test_t2_f8_03_single_neuron_trainable_mask_isolation() -> None:
    import torch
    from bhna.substrate import MaskedFFNLayer

    torch.manual_seed(2)
    layer = MaskedFFNLayer(64, 512, activation="gelu")
    k = 173
    mask = torch.zeros(512)
    mask[k] = 1.0
    layer.trainable_mask.copy_(mask)

    z = torch.randn(12, 64)
    layer(z, torch.ones(512)).pow(2).sum().backward()

    assert layer.W1.grad[k].abs().sum().item() > 0.0
    assert layer.b1.grad[k].abs().item() > 0.0
    assert layer.W2.grad[:, k].abs().sum().item() > 0.0

    w1_other = torch.cat([layer.W1.grad[:k], layer.W1.grad[k + 1 :]], dim=0)
    b1_other = torch.cat([layer.b1.grad[:k], layer.b1.grad[k + 1 :]], dim=0)
    w2_other = torch.cat([layer.W2.grad[:, :k], layer.W2.grad[:, k + 1 :]], dim=1)
    assert torch.all(w1_other == 0.0)
    assert torch.all(b1_other == 0.0)
    assert torch.all(w2_other == 0.0)


def test_t2_f8_04_invalid_mask_shape_and_unsupported_activation_fail() -> None:
    import torch
    from bhna.substrate import MaskedFFNLayer

    layer = MaskedFFNLayer(64, 512, activation="gelu")
    with pytest.raises((RuntimeError, ValueError)):
        layer(torch.randn(4, 64), torch.ones(511))

    with pytest.raises((ValueError, KeyError, RuntimeError)):
        MaskedFFNLayer(64, 512, activation="unsupported_activation_xyz")


def test_t2_f8_05_unbatched_and_3d_sequence_inputs_supported() -> None:
    import torch
    from bhna.substrate import MaskedFFNLayer

    layer = MaskedFFNLayer(64, 512, activation="gelu")
    mask = torch.ones(512)

    out_1d, acts_1d = layer(torch.randn(64), mask, return_acts=True)
    assert out_1d.shape == (64,) and acts_1d.shape == (512,)

    out_3d, acts_3d = layer(torch.randn(4, 5, 64), mask, return_acts=True)
    assert out_3d.shape == (4, 5, 64) and acts_3d.shape == (4, 5, 512)


# ---------------------------------------------------------------------------
# F9: BHNASubstrate boundaries & negatives (6 tests)
# ---------------------------------------------------------------------------


def test_t2_f9_01_wrong_in_dim_rejected(bhna_config: dict) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    model = BHNASubstrate(bhna_config)
    with pytest.raises((RuntimeError, ValueError)):
        model(torch.randn(4, 8), mask=model.get_general_mask())

    bad_cfg = copy.deepcopy(bhna_config)
    bad_cfg["model"]["in_dim"] = 8
    try:
        bad_model = BHNASubstrate(bad_cfg)
        with pytest.raises((RuntimeError, ValueError)):
            bad_model(torch.randn(4, 26))
    except (ValueError, AssertionError):
        pass


def test_t2_f9_02_default_mask_none_executes_cleanly(bhna_config: dict) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    model = BHNASubstrate(bhna_config)
    out = model(torch.randn(6, 26), mask=None)
    assert out.shape == (6, 4)
    assert torch.isfinite(out).all()


def test_t2_f9_03_count_params_and_flops_monotonicity(bhna_config: dict) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    model = BHNASubstrate(bhna_config)
    d_sub = int(bhna_config["model"]["d_substrate"])
    zero_mask = torch.zeros(d_sub)
    gen_mask = model.get_general_mask()
    one_mask = torch.ones(d_sub)

    p_z, tot_z = model.count_params(zero_mask)
    p_g, tot_g = model.count_params(gen_mask)
    p_o, tot_o = model.count_params(one_mask)
    assert tot_z == tot_g == tot_o
    assert p_z < p_g < p_o <= tot_o

    f_z = model.count_active_flops(zero_mask)
    f_g = model.count_active_flops(gen_mask)
    f_o = model.count_active_flops(one_mask)
    assert f_z < f_g < f_o


def test_t2_f9_04_freeze_phase1_is_idempotent(bhna_config: dict) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    model = BHNASubstrate(bhna_config)
    ga_end = general_end(bhna_config)
    model.freeze_phase1()
    masks_1 = [layer.trainable_mask.clone() for layer in model.layers]
    model.freeze_phase1()
    masks_2 = [layer.trainable_mask.clone() for layer in model.layers]

    for m1, m2 in zip(masks_1, masks_2):
        assert torch.equal(m1, m2)
        assert torch.all(m2[:ga_end] == 0.0)
        assert torch.all(m2[ga_end:] == 1.0)


def test_t2_f9_05_get_slice_mask_boundaries_and_invalid_bounds(bhna_config: dict) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    model = BHNASubstrate(bhna_config)
    d_sub = int(bhna_config["model"]["d_substrate"])
    empty = model.get_slice_mask(10, 10)
    assert torch.all(empty == 0.0)

    for bad_s, bad_e in ((-1, 10), (0, d_sub + 1), (20, 10)):
        with pytest.raises((ValueError, IndexError, AssertionError)):
            model.get_slice_mask(bad_s, bad_e)


def test_t2_f9_06_autoregressive_depth3_differentiable(bhna_config: dict) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    model = BHNASubstrate(bhna_config)
    mask = model.get_general_mask()
    model.set_trainable_mask(mask)

    bsz = 8
    y_hat = model.forward_autoregressive_depth3(
        torch.randn(bsz, 4),
        torch.randint(0, 6, (bsz,)),
        torch.randn(bsz, 4),
        torch.randint(0, 6, (bsz,)),
        torch.randn(bsz, 4),
        torch.randint(0, 6, (bsz,)),
        torch.randn(bsz, 4),
        mask=mask,
    )
    assert y_hat.shape == (bsz, 4)
    y_hat.pow(2).sum().backward()
    assert model.layers[0].W1.grad[: general_end(bhna_config)].abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# F10: Phase 3 parameter-safety negative controls & boundary slices (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f10_01_negative_control_nonzero_weight_decay_drifts_frozen_weights(
    bhna_config: dict,
) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    torch.manual_seed(11)
    model = BHNASubstrate(bhna_config)
    ga_end = general_end(bhna_config)
    model.freeze_phase1()
    s_start, s_end = slice_bounds(bhna_config)["S1_priv"]
    model.set_trainable_mask(model.get_slice_mask(s_start, s_end))

    w1_before = model.layers[0].W1[:ga_end].detach().clone()
    opt_bad = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
    opt_bad.zero_grad()
    model(torch.randn(8, 26), mask=model.get_general_mask()).pow(2).sum().backward()
    opt_bad.step()

    assert not torch.allclose(model.layers[0].W1[:ga_end], w1_before, rtol=0.0, atol=0.0), (
        "Expected non-zero weight_decay to decay frozen slice even with zeroed grad"
    )


def test_t2_f10_02_negative_control_stale_optimizer_momentum_drifts_frozen_weights(
    bhna_config: dict,
) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    torch.manual_seed(12)
    model = BHNASubstrate(bhna_config)
    ga_end = general_end(bhna_config)
    gen_mask = model.get_general_mask()
    model.set_trainable_mask(gen_mask)
    stale_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)

    # Accumulate Phase 1 momentum in stale_opt
    for _ in range(2):
        stale_opt.zero_grad()
        model(torch.randn(8, 26), mask=gen_mask).pow(2).sum().backward()
        stale_opt.step()

    # Now freeze general slice via trainable_mask, but reuse stale_opt
    s_start, s_end = slice_bounds(bhna_config)["S1_priv"]
    model.freeze_phase1()
    model.set_trainable_mask(model.get_slice_mask(s_start, s_end))
    w1_before = model.layers[0].W1[:ga_end].detach().clone()

    stale_opt.zero_grad()
    model(torch.randn(8, 26), mask=model.get_slice_mask(0, s_end)).pow(2).sum().backward()
    stale_opt.step()

    assert not torch.allclose(model.layers[0].W1[:ga_end], w1_before, rtol=0.0, atol=0.0), (
        "Expected stale AdamW momentum to drift frozen slice without fresh optimizer"
    )


def test_t2_f10_03_upper_boundary_slices_s6_and_d_vec_5step_safety(bhna_config: dict) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    bounds = slice_bounds(bhna_config)
    ga_end = general_end(bhna_config)
    for slice_name in ("S6_priv", "D_vec_priv"):
        torch.manual_seed(13)
        model = BHNASubstrate(bhna_config)
        model.freeze_phase1()
        s_start, s_end = bounds[slice_name]
        s_mask = model.get_slice_mask(s_start, s_end)
        model.set_trainable_mask(s_mask)

        w1_init = [l.W1.detach().clone() for l in model.layers]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
        eval_mask = (model.get_general_mask() + s_mask).clamp(max=1.0)
        for _ in range(5):
            opt.zero_grad()
            model(torch.randn(16, 26), mask=eval_mask).pow(2).sum().backward()
            opt.step()

        for i, layer in enumerate(model.layers):
            assert torch.allclose(layer.W1[:ga_end], w1_init[i][:ga_end], rtol=0.0, atol=0.0)
            assert torch.allclose(layer.W1[ga_end:s_start], w1_init[i][ga_end:s_start], rtol=0.0, atol=0.0)
            if s_end < layer.W1.shape[0]:
                assert torch.allclose(layer.W1[s_end:], w1_init[i][s_end:], rtol=0.0, atol=0.0)
            assert not torch.allclose(layer.W1[s_start:s_end], w1_init[i][s_start:s_end], rtol=0.0, atol=0.0)


def test_t2_f10_04_phase3_single_op_encoding_5step_safety(bhna_config: dict) -> None:
    import torch
    from bhna.data import NONE_OP, encode_sample
    from bhna.substrate import BHNASubstrate

    torch.manual_seed(14)
    model = BHNASubstrate(bhna_config)
    ga_end = general_end(bhna_config)
    s_start, s_end = slice_bounds(bhna_config)["S2_priv"]
    model.freeze_phase1()
    s_mask = model.get_slice_mask(s_start, s_end)
    model.set_trainable_mask(s_mask)

    stem_w = model.input_stem.weight.detach().clone()
    gen_w1 = model.layers[0].W1[:ga_end].detach().clone()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)

    for _ in range(5):
        x_enc = encode_sample(
            torch.randn(16, 4),
            torch.ones(16, dtype=torch.long),
            torch.randn(16, 4),
            torch.full((16,), NONE_OP, dtype=torch.long),
            torch.zeros(16, 4),
        )
        opt.zero_grad()
        model(x_enc, mask=(model.get_general_mask() + s_mask).clamp(max=1.0)).pow(2).sum().backward()
        opt.step()

    assert torch.allclose(model.input_stem.weight, stem_w, rtol=0.0, atol=0.0)
    assert torch.allclose(model.layers[0].W1[:ga_end], gen_w1, rtol=0.0, atol=0.0)


def test_t2_f10_05_phase3_freeze_schedule_and_norm_preservation(bhna_config: dict) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    p3_frozen = set(bhna_config["freeze_schedule"]["phase_3"]["frozen"])
    assert {"general_active", "input_stem", "norms", "readout"}.issubset(p3_frozen)

    model = BHNASubstrate(bhna_config)
    model.freeze_phase1()
    ga_end = general_end(bhna_config)
    s_start, s_end = slice_bounds(bhna_config)["S1_priv"]
    model.set_trainable_mask(model.get_slice_mask(s_start, s_end))

    norm_before = [(l.norm.weight.detach().clone(), l.norm.bias.detach().clone()) for l in model.layers]
    readout_before = model.readout.weight.detach().clone()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    for _ in range(5):
        opt.zero_grad()
        model(torch.randn(8, 26), mask=model.get_slice_mask(0, s_end)).pow(2).sum().backward()
        opt.step()

    for i, layer in enumerate(model.layers):
        assert torch.allclose(layer.norm.weight, norm_before[i][0], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.norm.bias, norm_before[i][1], rtol=0.0, atol=0.0)
        assert torch.all(layer.trainable_mask[:ga_end] == 0.0)
    if not model.readout.weight.requires_grad:
        assert torch.allclose(model.readout.weight, readout_before, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# F11: Phase 1 training CLI & artifact boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f11_01_train_cli_missing_config_or_bad_flag_exits_nonzero(
    tmp_path: Path, bhna_root: Path, python_bin: str
) -> None:
    import os

    script = bhna_root / "scripts" / "01_train_general.py"
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{bhna_root}:{existing_pp}" if existing_pp else str(bhna_root)

    help_proc = subprocess.run(
        [python_bin, str(script), "--help"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    flag = (
        ["--config", "/nonexistent_bhna_cfg_xyz.yaml"]
        if "--config" in help_proc.stdout
        else ["--definitely-invalid-flag-xyz"]
    )
    proc = subprocess.run(
        [python_bin, str(script), *flag],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0


def test_t2_f11_02_result_jsons_strict_valid_json_and_param_bounds(
    results_dir: Path, bhna_config: dict
) -> None:
    for seed in bhna_config["seeds"]:
        data = load_strict_json(results_dir / f"phase1_general_seed{seed}.json")
        assert 0 < int(data["active_params"]) <= int(data["total_params"])
        assert int(data["active_flops"]) > 0


def test_t2_f11_03_no_cross_seed_checkpoint_path_mismatch(
    results_dir: Path, bhna_config: dict
) -> None:
    for seed in bhna_config["seeds"]:
        data = load_strict_json(results_dir / f"phase1_general_seed{seed}.json")
        ckpt_str = str(data["checkpoint_path"])
        assert f"seed{seed}" in ckpt_str
        for other in bhna_config["seeds"]:
            if other != seed:
                assert f"seed{other}" not in ckpt_str


def test_t2_f11_04_saved_checkpoints_finite_and_distinct_across_seeds(
    checkpoints_dir: Path, bhna_config: dict
) -> None:
    import torch

    sds = [
        extract_state_dict(torch.load(checkpoints_dir / f"phase1_general_seed{s}.pt", map_location="cpu", weights_only=False))
        for s in bhna_config["seeds"]
    ]
    for sd in sds:
        for t in sd.values():
            assert torch.isfinite(t).all()

    first_key = "input_stem.weight"
    for i in range(1, len(sds)):
        assert not torch.equal(sds[0][first_key], sds[i][first_key])


def test_t2_f11_05_depth3_r2_non_null_and_mean_iia_strictly_null(
    results_dir: Path, bhna_config: dict
) -> None:
    for seed in bhna_config["seeds"]:
        data = load_strict_json(results_dir / f"phase1_general_seed{seed}.json")
        assert data["depth3_r2"] is not None and math.isfinite(float(data["depth3_r2"]))
        assert data["mean_iia"] is None


# ---------------------------------------------------------------------------
# F12: Calibration & gate boundaries (5 tests)
# ---------------------------------------------------------------------------


def _passes_phase1_gate(atomic_r2: float, familiar_r2: float, heldout_r2: float) -> bool:
    return atomic_r2 >= 0.98 and familiar_r2 >= 0.95 and heldout_r2 <= 0.65


def test_t2_f12_01_gate_inclusive_boundary_logic() -> None:
    assert _passes_phase1_gate(0.98, 0.95, 0.65) is True
    assert _passes_phase1_gate(0.9799, 0.95, 0.65) is False
    assert _passes_phase1_gate(0.98, 0.9499, 0.65) is False
    assert _passes_phase1_gate(0.98, 0.95, 0.6501) is False


def test_t2_f12_02_calibration_rounds_never_exceed_three(
    results_dir: Path, bhna_config: dict
) -> None:
    assert int(bhna_config["gates"]["max_calibration_rounds"]) <= 3
    for seed in bhna_config["seeds"]:
        data = load_strict_json(results_dir / f"phase1_general_seed{seed}.json")
        if "calibration_round" in data:
            assert 0 <= int(data["calibration_round"]) <= 3


def test_t2_f12_03_no_l2_normalize_or_seventh_op_in_config_or_data(bhna_config: dict) -> None:
    from bhna.data import NUM_ACTIVE_OPS, OP_NAMES

    assert NUM_ACTIVE_OPS == 6
    assert len(bhna_config["data"]["ops"]) == 6
    assert not any("l2" in name.lower() or "norm" in name.lower() for name in OP_NAMES)


def test_t2_f12_04_familiar_r2_exceeds_heldout_r2_on_five_seed_mean(
    results_dir: Path, bhna_config: dict
) -> None:
    records = [load_strict_json(results_dir / f"phase1_general_seed{s}.json") for s in bhna_config["seeds"]]
    mean_fam = statistics.mean(float(r["familiar_r2"]) for r in records)
    mean_held = statistics.mean(float(r["heldout_r2"]) for r in records)
    assert mean_fam > mean_held


def test_t2_f12_05_mse_and_r2_consistency_across_seed_records(
    results_dir: Path, bhna_config: dict
) -> None:
    for seed in bhna_config["seeds"]:
        data = load_strict_json(results_dir / f"phase1_general_seed{seed}.json")
        for split in ("atomic", "familiar", "heldout", "depth3"):
            mse_key = f"{split}_mse"
            if mse_key in data:
                mse_val = float(data[mse_key])
                assert mse_val >= 0.0 and math.isfinite(mse_val)
                if split == "atomic" and float(data["atomic_r2"]) >= 0.98:
                    assert mse_val <= 0.03
                if split == "familiar" and float(data["familiar_r2"]) >= 0.95:
                    assert mse_val <= 0.06
