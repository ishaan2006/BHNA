"""Tier 1 core functional specification tests for F8-F12 (Substrate, Safety, Training Artifacts & Calibration)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from e2e_helpers import (
    compute_r2,
    extract_state_dict,
    general_end,
    load_strict_json,
    slice_bounds,
    validate_budget_and_slices,
)

pytestmark = pytest.mark.tier1


def _has_reserve_width(module: object, expected_units: int, d_model: int) -> bool:
    import torch.nn as nn

    assert isinstance(module, nn.Module)
    dims: set[int] = set()
    two_d_shapes: list[tuple[int, int]] = []
    for p in module.parameters():
        if p.ndim == 2:
            shape = (int(p.shape[0]), int(p.shape[1]))
            two_d_shapes.append(shape)
            dims.update(shape)
        elif p.ndim == 1:
            dims.add(int(p.shape[0]))
    if not dims or not two_d_shapes:
        return False
    has_expected_proj = (expected_units, d_model) in two_d_shapes or (
        d_model,
        expected_units,
    ) in two_d_shapes
    if expected_units == d_model:
        return dims == {expected_units} and has_expected_proj
    return (dims - {d_model}) == {expected_units} and has_expected_proj


# ---------------------------------------------------------------------------
# F8: MaskedFFNLayer & grad hooks (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f8_01_masked_ffn_layer_attributes_and_shapes() -> None:
    import torch.nn as nn
    from bhna.substrate import MaskedFFNLayer

    d_model, d_sub = 64, 512
    layer = MaskedFFNLayer(d_model=d_model, d_substrate=d_sub, activation="gelu")
    assert isinstance(layer.norm, nn.LayerNorm)
    assert tuple(layer.norm.normalized_shape) == (d_model,)
    assert tuple(layer.W1.shape) == (d_sub, d_model)
    assert tuple(layer.b1.shape) == (d_sub,)
    assert tuple(layer.W2.shape) == (d_model, d_sub)
    assert tuple(layer.trainable_mask.shape) == (d_sub,)


def test_t1_f8_02_forward_return_acts_shape_and_masked_zeros() -> None:
    import torch
    from bhna.substrate import MaskedFFNLayer

    torch.manual_seed(0)
    layer = MaskedFFNLayer(d_model=64, d_substrate=512, activation="gelu")
    z = torch.randn(10, 64)
    active_mask = torch.zeros(512)
    active_mask[:160] = 1.0

    out, acts = layer(z, active_mask, return_acts=True)
    assert out.shape == (10, 64)
    assert acts.shape == (10, 512)
    assert torch.all(acts[:, 160:] == 0.0)
    assert torch.count_nonzero(acts[:, :160]).item() > 0


def test_t1_f8_03_active_mask_isolates_inactive_weights_in_forward() -> None:
    import torch
    from bhna.substrate import MaskedFFNLayer

    torch.manual_seed(1)
    layer = MaskedFFNLayer(d_model=64, d_substrate=512, activation="gelu")
    z = torch.randn(8, 64)
    active_mask = torch.zeros(512)
    active_mask[40:120] = 1.0

    out_before = layer(z, active_mask).detach().clone()
    with torch.no_grad():
        layer.W1[:40].add_(5.0)
        layer.W1[120:].add_(-5.0)
        layer.b1[:40].add_(3.0)
        layer.b1[120:].add_(-3.0)
        layer.W2[:, :40].add_(7.0)
        layer.W2[:, 120:].add_(-7.0)
    out_after = layer(z, active_mask).detach()
    assert torch.allclose(out_before, out_after, rtol=0.0, atol=0.0)


def test_t1_f8_04_backward_gradient_hooks_mask_w1_b1_w2() -> None:
    import torch
    from bhna.substrate import MaskedFFNLayer

    torch.manual_seed(2)
    layer = MaskedFFNLayer(d_model=64, d_substrate=512, activation="gelu")
    tmask = torch.zeros(512)
    tmask[160:200] = 1.0
    layer.trainable_mask.copy_(tmask)

    z = torch.randn(12, 64)
    active_mask = torch.ones(512)
    out = layer(z, active_mask)
    loss = (out ** 2).sum()
    loss.backward()

    assert torch.all(layer.W1.grad[:160] == 0.0)
    assert torch.all(layer.W1.grad[200:] == 0.0)
    assert torch.all(layer.b1.grad[:160] == 0.0)
    assert torch.all(layer.b1.grad[200:] == 0.0)
    assert torch.all(layer.W2.grad[:, :160] == 0.0)
    assert torch.all(layer.W2.grad[:, 200:] == 0.0)

    assert layer.W1.grad[160:200].abs().sum().item() > 0.0
    assert layer.b1.grad[160:200].abs().sum().item() > 0.0
    assert layer.W2.grad[:, 160:200].abs().sum().item() > 0.0


def test_t1_f8_05_trainable_mask_hooks_reflect_dynamic_updates() -> None:
    import torch
    from bhna.substrate import MaskedFFNLayer

    torch.manual_seed(3)
    layer = MaskedFFNLayer(d_model=64, d_substrate=512, activation="gelu")
    z = torch.randn(8, 64)
    active_mask = torch.ones(512)

    m1 = torch.zeros(512)
    m1[:40] = 1.0
    layer.trainable_mask.copy_(m1)
    layer(z, active_mask).pow(2).sum().backward()
    assert layer.W1.grad[:40].abs().sum().item() > 0.0
    assert torch.all(layer.W1.grad[40:80] == 0.0)

    layer.zero_grad(set_to_none=True)
    m2 = torch.zeros(512)
    m2[40:80] = 1.0
    layer.trainable_mask.copy_(m2)
    layer(z, active_mask).pow(2).sum().backward()
    assert torch.all(layer.W1.grad[:40] == 0.0)
    assert layer.W1.grad[40:80].abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# F9: BHNASubstrate & reserve units (6 tests)
# ---------------------------------------------------------------------------


def test_t1_f9_01_substrate_architecture_and_reserve_modules(bhna_config: dict) -> None:
    import torch
    import torch.nn as nn
    from bhna.substrate import BHNASubstrate, MaskedFFNLayer

    model = BHNASubstrate(bhna_config)
    d_model = int(bhna_config["model"]["d_model"])
    num_layers = int(bhna_config["model"]["num_layers"])

    assert isinstance(model.input_stem, nn.Linear)
    assert model.input_stem.in_features == 26
    assert model.input_stem.out_features == d_model
    assert len(model.layers) == num_layers
    for layer in model.layers:
        assert isinstance(layer, MaskedFFNLayer)
    assert isinstance(model.readout, nn.Linear)
    assert model.readout.in_features == d_model
    assert model.readout.out_features == 4

    assert hasattr(model, "V_FFN") and hasattr(model, "H_FFN")
    assert _has_reserve_width(model.V_FFN, expected_units=96, d_model=d_model)
    assert _has_reserve_width(model.H_FFN, expected_units=32, d_model=d_model)
    assert float(model.alpha_V) == 0.0
    assert float(model.alpha_H) == 0.0
    if isinstance(model.alpha_V, torch.Tensor):
        assert not model.alpha_V.requires_grad
    if isinstance(model.alpha_H, torch.Tensor):
        assert not model.alpha_H.requires_grad


def test_t1_f9_02_reserve_units_zero_gate_invariance(bhna_config: dict) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    torch.manual_seed(5)
    model = BHNASubstrate(bhna_config)
    x_enc = torch.randn(16, 26)
    mask = model.get_general_mask()

    y_before = model(x_enc, mask=mask).detach().clone()
    with torch.no_grad():
        for p in model.V_FFN.parameters():
            p.add_(10.0)
        for p in model.H_FFN.parameters():
            p.add_(-10.0)
    y_after = model(x_enc, mask=mask)
    assert torch.allclose(y_before, y_after, rtol=0.0, atol=0.0)

    y_after.pow(2).sum().backward()
    for p in list(model.V_FFN.parameters()) + list(model.H_FFN.parameters()):
        assert p.grad is None or torch.all(p.grad == 0.0)


def test_t1_f9_03_general_and_slice_masks(bhna_config: dict) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    model = BHNASubstrate(bhna_config)
    d_sub = int(bhna_config["model"]["d_substrate"])
    ga_end = general_end(bhna_config)

    gmask = model.get_general_mask()
    assert tuple(gmask.shape) == (d_sub,)
    assert torch.all(gmask[:ga_end] == 1.0)
    assert torch.all(gmask[ga_end:] == 0.0)

    s_start, s_end = slice_bounds(bhna_config)["S1_priv"]
    smask = model.get_slice_mask(s_start, s_end)
    assert tuple(smask.shape) == (d_sub,)
    assert torch.all(smask[:s_start] == 0.0)
    assert torch.all(smask[s_start:s_end] == 1.0)
    assert torch.all(smask[s_end:] == 0.0)


def test_t1_f9_04_forward_autoregressive_depth3_matches_two_step_forward(bhna_config: dict) -> None:
    import torch
    from bhna.data import NONE_OP, encode_sample
    from bhna.substrate import BHNASubstrate

    torch.manual_seed(9)
    model = BHNASubstrate(bhna_config)
    model.eval()
    mask = model.get_general_mask()

    bsz = 12
    x = torch.randn(bsz, 4)
    op1 = torch.randint(0, 6, (bsz,))
    op2 = torch.randint(0, 6, (bsz,))
    op3 = torch.randint(0, 6, (bsz,))
    p1 = torch.randn(bsz, 4)
    p2 = torch.randn(bsz, 4)
    p3 = torch.randn(bsz, 4)

    with torch.no_grad():
        y_auto = model.forward_autoregressive_depth3(x, op1, p1, op2, p2, op3, p3, mask=mask)
        x_mid = model(encode_sample(x, op1, p1, op2, p2), mask=mask)
        none_ops = torch.full((bsz,), NONE_OP, dtype=torch.long)
        y_explicit = model(encode_sample(x_mid, op3, p3, none_ops, torch.zeros_like(p3)), mask=mask)

    assert y_auto.shape == (bsz, 4)
    assert torch.allclose(y_auto, y_explicit, atol=1e-6)


def test_t1_f9_05_count_params_and_active_flops(bhna_config: dict) -> None:
    from bhna.substrate import BHNASubstrate

    model = BHNASubstrate(bhna_config)
    gmask = model.get_general_mask()
    d_sub = int(bhna_config["model"]["d_substrate"])
    ga_end = general_end(bhna_config)
    wider_mask = model.get_slice_mask(0, ga_end + 40)
    full_mask = model.get_slice_mask(0, d_sub)

    act_g, tot_g = model.count_params(gmask)
    act_w, tot_w = model.count_params(wider_mask)
    act_f, tot_f = model.count_params(full_mask)

    assert tot_g == tot_w == tot_f
    assert 0 < act_g < act_w < act_f <= tot_g

    flops_g = model.count_active_flops(gmask)
    flops_w = model.count_active_flops(wider_mask)
    assert 0 < flops_g < flops_w


def test_t1_f9_06_freeze_phase1_freezes_stem_norms_and_general_slice(bhna_config: dict) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    model = BHNASubstrate(bhna_config)
    ga_end = general_end(bhna_config)
    model.freeze_phase1()

    for p in model.input_stem.parameters():
        assert not p.requires_grad
    for layer in model.layers:
        for p in layer.norm.parameters():
            assert not p.requires_grad
        assert torch.all(layer.trainable_mask[:ga_end] == 0.0)


# ---------------------------------------------------------------------------
# F10: Phase 3 parameter-safety contract (5 tests)
# ---------------------------------------------------------------------------


def _run_phase3_s1_safety_steps(bhna_config: dict, steps: int = 5):
    import torch
    from bhna.data import NONE_OP, encode_sample
    from bhna.substrate import BHNASubstrate

    torch.manual_seed(101)
    model = BHNASubstrate(bhna_config)
    model.freeze_phase1()

    s_start, s_end = slice_bounds(bhna_config)["S1_priv"]
    s_mask = model.get_slice_mask(s_start, s_end)
    model.set_trainable_mask(s_mask)

    snap = {
        "W1": [layer.W1.detach().clone() for layer in model.layers],
        "b1": [layer.b1.detach().clone() for layer in model.layers],
        "W2": [layer.W2.detach().clone() for layer in model.layers],
        "stem_w": model.input_stem.weight.detach().clone(),
        "stem_b": model.input_stem.bias.detach().clone(),
        "norms": [(l.norm.weight.detach().clone(), l.norm.bias.detach().clone()) for l in model.layers],
        "V": [p.detach().clone() for p in model.V_FFN.parameters()],
        "H": [p.detach().clone() for p in model.H_FFN.parameters()],
        "alpha_V": float(model.alpha_V),
        "alpha_H": float(model.alpha_H),
    }

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-2,
        weight_decay=0.0,
    )
    active_eval_mask = (model.get_general_mask() + s_mask).clamp(max=1.0)

    for _ in range(steps):
        x = torch.randn(32, 4)
        p1 = torch.randn(32, 4)
        x_enc = encode_sample(x, torch.zeros(32, dtype=torch.long), p1, torch.full((32,), NONE_OP, dtype=torch.long), torch.zeros(32, 4))
        target = torch.randn(32, 4)
        optimizer.zero_grad()
        pred = model(x_enc, mask=active_eval_mask)
        loss = torch.mean((pred - target) ** 2)
        loss.backward()
        optimizer.step()

    return model, snap, s_start, s_end


def test_t1_f10_01_phase3_5step_general_slice_bit_identical(bhna_config: dict) -> None:
    import torch

    model, snap, s_start, _ = _run_phase3_s1_safety_steps(bhna_config)
    ga_end = general_end(bhna_config)
    assert s_start == ga_end
    for i, layer in enumerate(model.layers):
        assert torch.allclose(layer.W1[:ga_end], snap["W1"][i][:ga_end], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.b1[:ga_end], snap["b1"][i][:ga_end], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.W2[:, :ga_end], snap["W2"][i][:, :ga_end], rtol=0.0, atol=0.0)


def test_t1_f10_02_phase3_5step_inactive_slots_bit_identical(bhna_config: dict) -> None:
    import torch

    model, snap, _, s_end = _run_phase3_s1_safety_steps(bhna_config)
    for i, layer in enumerate(model.layers):
        assert torch.allclose(layer.W1[s_end:], snap["W1"][i][s_end:], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.b1[s_end:], snap["b1"][i][s_end:], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.W2[:, s_end:], snap["W2"][i][:, s_end:], rtol=0.0, atol=0.0)


def test_t1_f10_03_phase3_5step_stem_and_norms_bit_identical(bhna_config: dict) -> None:
    import torch

    model, snap, _, _ = _run_phase3_s1_safety_steps(bhna_config)
    assert torch.allclose(model.input_stem.weight, snap["stem_w"], rtol=0.0, atol=0.0)
    assert torch.allclose(model.input_stem.bias, snap["stem_b"], rtol=0.0, atol=0.0)
    for i, layer in enumerate(model.layers):
        nw, nb = snap["norms"][i]
        assert torch.allclose(layer.norm.weight, nw, rtol=0.0, atol=0.0)
        assert torch.allclose(layer.norm.bias, nb, rtol=0.0, atol=0.0)


def test_t1_f10_04_phase3_5step_reserve_units_bit_identical(bhna_config: dict) -> None:
    import torch

    model, snap, _, _ = _run_phase3_s1_safety_steps(bhna_config)
    for p_now, p_old in zip(model.V_FFN.parameters(), snap["V"]):
        assert torch.allclose(p_now, p_old, rtol=0.0, atol=0.0)
    for p_now, p_old in zip(model.H_FFN.parameters(), snap["H"]):
        assert torch.allclose(p_now, p_old, rtol=0.0, atol=0.0)
    assert float(model.alpha_V) == snap["alpha_V"] == 0.0
    assert float(model.alpha_H) == snap["alpha_H"] == 0.0


def test_t1_f10_05_phase3_5step_specialist_slice_actually_updates(bhna_config: dict) -> None:
    import torch

    model, snap, s_start, s_end = _run_phase3_s1_safety_steps(bhna_config)
    for i, layer in enumerate(model.layers):
        assert not torch.allclose(layer.W1[s_start:s_end], snap["W1"][i][s_start:s_end], rtol=0.0, atol=0.0)
        assert not torch.allclose(layer.b1[s_start:s_end], snap["b1"][i][s_start:s_end], rtol=0.0, atol=0.0)
        assert not torch.allclose(layer.W2[:, s_start:s_end], snap["W2"][i][:, s_start:s_end], rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# F11: 5-seed Phase 1 training & artifacts (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f11_01_all_5_checkpoints_load_strict_and_finite(
    checkpoints_dir: Path, bhna_config: dict
) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    for seed in bhna_config["seeds"]:
        ckpt_path = checkpoints_dir / f"phase1_general_seed{seed}.pt"
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = extract_state_dict(payload)
        model = BHNASubstrate(bhna_config)
        model.load_state_dict(sd, strict=True)
        for name, tensor in model.state_dict().items():
            assert torch.isfinite(tensor).all(), f"Non-finite tensor {name} in {ckpt_path}"


def test_t1_f11_02_all_5_result_jsons_have_required_schema(
    results_dir: Path, bhna_config: dict
) -> None:
    required_keys = {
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
    }
    for seed in bhna_config["seeds"]:
        data = load_strict_json(results_dir / f"phase1_general_seed{seed}.json")
        missing = required_keys - set(data.keys())
        assert not missing, f"Seed {seed} JSON missing keys: {sorted(missing)}"
        assert data["experiment_id"] == bhna_config["experiment_id"]


def test_t1_f11_03_result_json_seed_checkpoint_path_and_null_iia(
    bhna_root: Path, results_dir: Path, bhna_config: dict
) -> None:
    for seed in bhna_config["seeds"]:
        data = load_strict_json(results_dir / f"phase1_general_seed{seed}.json")
        assert int(data["seed"]) == int(seed)
        assert data["mean_iia"] is None
        ckpt_rel = Path(data["checkpoint_path"])
        ckpt_abs = ckpt_rel if ckpt_rel.is_absolute() else (bhna_root / ckpt_rel)
        assert ckpt_abs.is_file(), f"checkpoint_path does not exist: {ckpt_abs}"
        assert f"seed{seed}.pt" in ckpt_abs.name


def test_t1_f11_04_result_json_params_and_flops_match_substrate(
    results_dir: Path, bhna_config: dict
) -> None:
    from bhna.substrate import BHNASubstrate

    model = BHNASubstrate(bhna_config)
    gmask = model.get_general_mask()
    expected_active, expected_total = model.count_params(gmask)
    expected_flops = model.count_active_flops(gmask)

    for seed in bhna_config["seeds"]:
        data = load_strict_json(results_dir / f"phase1_general_seed{seed}.json")
        assert int(data["active_params"]) == int(expected_active)
        assert int(data["total_params"]) == int(expected_total)
        assert int(data["active_flops"]) == int(expected_flops)


def test_t1_f11_05_saved_checkpoint_inactive_slots_isolated_and_freeze_ready(
    checkpoints_dir: Path, bhna_config: dict
) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    ref_model = BHNASubstrate(bhna_config)
    ga_end = general_end(bhna_config)
    gmask = ref_model.get_general_mask()

    ref_w1_stds = [float(layer.W1[ga_end:].detach().std().item()) for layer in ref_model.layers]
    ref_w2_stds = [float(layer.W2[:, ga_end:].detach().std().item()) for layer in ref_model.layers]

    x_enc = torch.randn(16, 26)
    for seed in bhna_config["seeds"]:
        ckpt_path = checkpoints_dir / f"phase1_general_seed{seed}.pt"
        sd = extract_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
        model = BHNASubstrate(bhna_config)
        model.load_state_dict(sd, strict=True)
        model.eval()

        for i, layer in enumerate(model.layers):
            w1_std = float(layer.W1[ga_end:].detach().std().item())
            w2_std = float(layer.W2[:, ga_end:].detach().std().item())
            assert ref_w1_stds[i] > 0.0 and ref_w2_stds[i] > 0.0
            assert 0.90 <= (w1_std / ref_w1_stds[i]) <= 1.10, (
                f"Seed {seed} layer {i} inactive W1[ga_end:] scale drifted/decayed: "
                f"{w1_std:.6g} vs fresh init {ref_w1_stds[i]:.6g}"
            )
            assert 0.90 <= (w2_std / ref_w2_stds[i]) <= 1.10, (
                f"Seed {seed} layer {i} inactive W2[:, ga_end:] scale drifted/decayed: "
                f"{w2_std:.6g} vs fresh init {ref_w2_stds[i]:.6g}"
            )

        with torch.no_grad():
            y_orig = model(x_enc, mask=gmask).clone()
            for layer in model.layers:
                layer.W1[ga_end:].zero_()
                layer.b1[ga_end:].zero_()
                layer.W2[:, ga_end:].zero_()
            y_zeroed = model(x_enc, mask=gmask)
        assert torch.allclose(y_orig, y_zeroed, rtol=0.0, atol=0.0)

        model.freeze_phase1()
        for layer in model.layers:
            assert torch.all(layer.trainable_mask[:ga_end] == 0.0)


# ---------------------------------------------------------------------------
# F12: Gate calibration & config sync (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f12_01_five_seed_metrics_finite_and_rounds_within_cap(
    results_dir: Path, bhna_config: dict
) -> None:
    import math

    max_rounds = int(bhna_config["gates"]["max_calibration_rounds"])
    assert max_rounds <= 3
    for seed in bhna_config["seeds"]:
        data = load_strict_json(results_dir / f"phase1_general_seed{seed}.json")
        for k in ("atomic_r2", "familiar_r2", "heldout_r2", "depth3_r2"):
            assert math.isfinite(float(data[k]))
        if "calibration_round" in data:
            assert 0 <= int(data["calibration_round"]) <= 3


def test_t1_f12_02_phase1_gate_outcome_or_round3_diagnostic_stop(
    results_dir: Path, bhna_config: dict
) -> None:
    import statistics

    records = [load_strict_json(results_dir / f"phase1_general_seed{s}.json") for s in bhna_config["seeds"]]
    mean_atomic = statistics.mean(float(r["atomic_r2"]) for r in records)
    mean_familiar = statistics.mean(float(r["familiar_r2"]) for r in records)
    mean_heldout = statistics.mean(float(r["heldout_r2"]) for r in records)

    gates = bhna_config["gates"]
    all_passed = all(bool(r.get("gate_passed", True)) for r in records)
    if all_passed:
        assert mean_atomic >= float(gates["atomic_r2_min"])
        assert mean_familiar >= float(gates["familiar_r2_min"])
        assert mean_heldout <= float(gates["heldout_r2_max"])
    else:
        for r in records:
            assert int(r["calibration_round"]) == 3
            for k in ("atomic_r2", "familiar_r2", "heldout_r2", "depth3_r2", "atomic_mse", "familiar_mse", "heldout_mse"):
                assert isinstance(r[k], (int, float))


def test_t1_f12_03_no_l2_normalize_or_seventh_op_added(bhna_config: dict) -> None:
    from bhna.data import IN_DIM, NONE_OP, NUM_ACTIVE_OPS, OP_NAMES

    assert NUM_ACTIVE_OPS == 6
    assert NONE_OP == 6
    assert IN_DIM == 26
    assert len(OP_NAMES) == 7
    assert int(bhna_config["data"]["num_active_ops"]) == 6
    assert bhna_config["gates"].get("allow_l2_normalize", False) is False
    assert bhna_config["gates"].get("allow_seventh_op", False) is False


def test_t1_f12_04_config_synchronized_with_checkpoints_and_results(
    checkpoints_dir: Path, results_dir: Path, bhna_config: dict
) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    model_cfg = bhna_config["model"]
    fam_offsets = tuple(int(d) for d in bhna_config["data"]["familiar_offsets"])
    held_offsets = tuple(int(d) for d in bhna_config["data"]["heldout_offsets"])
    assert fam_offsets in {(1, 2, 3), (1, 2), (1,)}
    assert sorted(fam_offsets + held_offsets) == [1, 2, 3, 4, 5]

    for seed in bhna_config["seeds"]:
        sd = extract_state_dict(
            torch.load(checkpoints_dir / f"phase1_general_seed{seed}.pt", map_location="cpu", weights_only=False)
        )
        sub = BHNASubstrate(bhna_config)
        sub.load_state_dict(sd, strict=True)
        assert sub.input_stem.out_features == int(model_cfg["d_model"])
        assert len(sub.layers) == int(model_cfg["num_layers"])
        assert sub.layers[0].W1.shape[0] == int(model_cfg["d_substrate"])

        res = load_strict_json(results_dir / f"phase1_general_seed{seed}.json")
        act_p, tot_p = sub.count_params(sub.get_general_mask())
        assert int(res["active_params"]) == act_p
        assert int(res["total_params"]) == tot_p


def test_t1_f12_05_proportional_expansion_and_disjoint_slices_after_calibration(
    bhna_config: dict,
) -> None:
    validate_budget_and_slices(copy.deepcopy(bhna_config))
