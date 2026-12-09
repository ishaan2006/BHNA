"""Tier 3 pairwise cross-feature integration tests (15 tests)."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest

from e2e_helpers import (
    compute_mse,
    compute_r2,
    extract_state_dict,
    general_end,
    load_strict_json,
    slice_bounds,
)

pytestmark = pytest.mark.tier3


def _small_cfg(bhna_config: dict, n_train: int = 128, n_eval: int = 64, batch_size: int = 32) -> dict:
    cfg = copy.deepcopy(bhna_config)
    cfg["data"]["n_train"] = n_train
    cfg["data"]["n_eval"] = n_eval
    cfg["training"]["batch_size"] = batch_size
    return cfg


def test_t3_01_config_x_cyclic_splits_and_datasets(bhna_config: dict) -> None:
    import torch
    from bhna.data import CompositionalDataset, get_cyclic_splits

    fam_offsets = tuple(int(d) for d in bhna_config["data"]["familiar_offsets"])
    held_offsets = tuple(int(d) for d in bhna_config["data"]["heldout_offsets"])
    min_norm = float(bhna_config["data"]["min_param_norm"])

    fam, held = get_cyclic_splits(fam_offsets)
    assert len(fam) == 6 * len(fam_offsets)
    assert len(held) == 6 * len(held_offsets)
    assert sorted(fam_offsets + held_offsets) == [1, 2, 3, 4, 5]

    ds = CompositionalDataset("familiar", n_samples=64, seed=0, familiar_offsets=fam_offsets, min_param_norm=min_norm)
    for idx in range(len(ds)):
        x_enc, _ = ds[idx]
        assert float(torch.linalg.norm(x_enc[11:15]).item()) >= min_norm - 1e-6
        assert float(torch.linalg.norm(x_enc[22:26]).item()) >= min_norm - 1e-6


def test_t3_02_config_x_deterministic_loaders_across_seeds(bhna_config: dict) -> None:
    import torch
    from bhna.data import make_dataloaders

    cfg = _small_cfg(bhna_config, n_train=96, n_eval=48, batch_size=24)
    for seed in bhna_config["seeds"]:
        l1 = make_dataloaders(seed, cfg)
        l2 = make_dataloaders(seed, cfg)
        assert len(l1["train_mixed"].dataset) == 96
        assert len(l1["atomic"].dataset) == 48
        b1 = next(iter(l1["train_mixed"]))
        b2 = next(iter(l2["train_mixed"]))
        assert b1[0].shape == (24, 26)
        assert torch.equal(b1[0], b2[0]) and torch.equal(b1[1], b2[1])


def test_t3_03_atomic_ops_x_leakage_verifier(bhna_config: dict) -> None:
    from bhna.data import NUM_ACTIVE_OPS, verify_no_algebraic_leakage

    assert NUM_ACTIVE_OPS == 6
    fam_offsets = tuple(int(d) for d in bhna_config["data"]["familiar_offsets"])
    res = verify_no_algebraic_leakage(familiar_offsets=fam_offsets, n_probes=32, seed=0)
    assert isinstance(res, dict)
    if "passed" in res:
        assert res["passed"] is True


def test_t3_04_ops_plus_depth3_tuples_x_oracle(bhna_config: dict) -> None:
    import torch
    from bhna.data import CompositionalDataset, apply_op

    fam_offsets = tuple(int(d) for d in bhna_config["data"]["familiar_offsets"])
    ds_d3 = CompositionalDataset("depth3", n_samples=80, seed=0, familiar_offsets=fam_offsets)
    preds3, targets3 = [], []
    for idx in range(len(ds_d3)):
        x, op1, p1, op2, p2, op3, p3, y = ds_d3[idx]
        preds3.append(apply_op(int(op3), apply_op(int(op2), apply_op(int(op1), x, p1), p2), p3))
        targets3.append(y)
    assert compute_r2(torch.stack(preds3), torch.stack(targets3)) >= 0.999999

    ds_mix = CompositionalDataset("train_mixed", n_samples=80, seed=0, familiar_offsets=fam_offsets)
    predsm, targetsm = [], []
    for idx in range(len(ds_mix)):
        x_enc, y = ds_mix[idx]
        predsm.append(
            apply_op(
                int(x_enc[15:22].argmax()),
                apply_op(int(x_enc[4:11].argmax()), x_enc[0:4], x_enc[11:15]),
                x_enc[22:26],
            )
        )
        targetsm.append(y)
    assert compute_r2(torch.stack(predsm), torch.stack(targetsm)) >= 0.999999


def test_t3_05_dataloaders_x_substrate_forward_and_depth3(bhna_config: dict) -> None:
    import torch
    from bhna.data import make_dataloaders
    from bhna.substrate import BHNASubstrate

    cfg = _small_cfg(bhna_config, n_train=64, n_eval=32, batch_size=16)
    loaders = make_dataloaders(0, cfg)
    model = BHNASubstrate(cfg)
    mask = model.get_general_mask()

    x_enc, _ = next(iter(loaders["train_mixed"]))
    out_2 = model(x_enc, mask=mask)
    assert out_2.shape == (16, 4) and torch.isfinite(out_2).all()

    x, op1, p1, op2, p2, op3, p3, _ = next(iter(loaders["depth3"]))
    out_3 = model.forward_autoregressive_depth3(x, op1, p1, op2, p2, op3, p3, mask=mask)
    assert out_3.shape == (16, 4) and torch.isfinite(out_3).all()


def test_t3_06_config_slices_x_substrate_budget_and_counters(bhna_config: dict) -> None:
    from bhna.substrate import BHNASubstrate

    model = BHNASubstrate(bhna_config)
    d_sub = int(bhna_config["model"]["d_substrate"])
    ga_end = general_end(bhna_config)
    assert model.layers[0].W1.shape == (d_sub, int(bhna_config["model"]["d_model"]))
    assert len(model.layers) == int(bhna_config["model"]["num_layers"])

    gmask = model.get_general_mask()
    act_p, tot_p = model.count_params(gmask)
    assert 0 < act_p < tot_p
    assert int(gmask.sum().item()) == ga_end


def test_t3_07_grad_hooks_plus_freeze_phase1_x_s2_specialist_training(bhna_config: dict) -> None:
    import torch
    from bhna.data import NONE_OP, encode_sample
    from bhna.substrate import BHNASubstrate

    torch.manual_seed(77)
    model = BHNASubstrate(bhna_config)
    bounds = slice_bounds(bhna_config)
    ga_end = general_end(bhna_config)
    s2_s, s2_e = bounds["S2_priv"]

    model.freeze_phase1()
    s2_mask = model.get_slice_mask(s2_s, s2_e)
    model.set_trainable_mask(s2_mask)

    w1_snap = [l.W1.detach().clone() for l in model.layers]
    stem_snap = model.input_stem.weight.detach().clone()
    norm_snap = [l.norm.weight.detach().clone() for l in model.layers]
    v_snap = [p.detach().clone() for p in model.V_FFN.parameters()]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    eval_mask = (model.get_general_mask() + s2_mask).clamp(max=1.0)
    for _ in range(5):
        x_enc = encode_sample(
            torch.randn(16, 4),
            torch.full((16,), 2, dtype=torch.long),
            torch.randn(16, 4),
            torch.full((16,), NONE_OP, dtype=torch.long),
            torch.zeros(16, 4),
        )
        opt.zero_grad()
        model(x_enc, mask=eval_mask).pow(2).sum().backward()
        opt.step()

    for i, layer in enumerate(model.layers):
        assert torch.allclose(layer.W1[:ga_end], w1_snap[i][:ga_end], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.W1[ga_end:s2_s], w1_snap[i][ga_end:s2_s], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.W1[s2_e:], w1_snap[i][s2_e:], rtol=0.0, atol=0.0)
        assert not torch.allclose(layer.W1[s2_s:s2_e], w1_snap[i][s2_s:s2_e], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.norm.weight, norm_snap[i], rtol=0.0, atol=0.0)
    assert torch.allclose(model.input_stem.weight, stem_snap, rtol=0.0, atol=0.0)
    for p_now, p_old in zip(model.V_FFN.parameters(), v_snap):
        assert torch.allclose(p_now, p_old, rtol=0.0, atol=0.0)


def test_t3_08_substrate_counters_x_all_seed_jsons(
    results_dir: Path, bhna_config: dict
) -> None:
    from bhna.substrate import BHNASubstrate

    model = BHNASubstrate(bhna_config)
    gmask = model.get_general_mask()
    act_p, tot_p = model.count_params(gmask)
    flops = model.count_active_flops(gmask)

    for seed in bhna_config["seeds"]:
        res = load_strict_json(results_dir / f"phase1_general_seed{seed}.json")
        assert int(res["active_params"]) == int(act_p)
        assert int(res["total_params"]) == int(tot_p)
        assert int(res["active_flops"]) == int(flops)


def test_t3_09_eval_loaders_x_checkpoint_atomic_and_familiar_reeval(
    checkpoints_dir: Path, results_dir: Path, bhna_config: dict
) -> None:
    import torch
    from bhna.data import make_dataloaders
    from bhna.substrate import BHNASubstrate

    sd = extract_state_dict(
        torch.load(checkpoints_dir / "phase1_general_seed0.pt", map_location="cpu", weights_only=False)
    )
    model = BHNASubstrate(bhna_config)
    model.load_state_dict(sd, strict=True)
    model.eval()
    gmask = model.get_general_mask()
    loaders = make_dataloaders(0, bhna_config)
    reported = load_strict_json(results_dir / "phase1_general_seed0.json")

    for split in ("atomic", "familiar"):
        preds, targets = [], []
        with torch.no_grad():
            for x_enc, y in loaders[split]:
                preds.append(model(x_enc, mask=gmask))
                targets.append(y)
        r2_val = compute_r2(torch.cat(preds), torch.cat(targets))
        assert r2_val == pytest.approx(float(reported[f"{split}_r2"]), abs=1e-4)
        if f"{split}_mse" in reported:
            mse_val = compute_mse(torch.cat(preds), torch.cat(targets))
            assert mse_val == pytest.approx(float(reported[f"{split}_mse"]), abs=1e-4)


def test_t3_10_depth3_loader_x_checkpoint_autoregressive_reeval(
    checkpoints_dir: Path, results_dir: Path, bhna_config: dict
) -> None:
    import torch
    from bhna.data import make_dataloaders
    from bhna.substrate import BHNASubstrate

    sd = extract_state_dict(
        torch.load(checkpoints_dir / "phase1_general_seed0.pt", map_location="cpu", weights_only=False)
    )
    model = BHNASubstrate(bhna_config)
    model.load_state_dict(sd, strict=True)
    model.eval()
    gmask = model.get_general_mask()
    d3_loader = make_dataloaders(0, bhna_config)["depth3"]
    reported = load_strict_json(results_dir / "phase1_general_seed0.json")

    preds, targets = [], []
    with torch.no_grad():
        for x, op1, p1, op2, p2, op3, p3, y in d3_loader:
            preds.append(model.forward_autoregressive_depth3(x, op1, p1, op2, p2, op3, p3, mask=gmask))
            targets.append(y)
    r2_d3 = compute_r2(torch.cat(preds), torch.cat(targets))
    assert r2_d3 == pytest.approx(float(reported["depth3_r2"]), abs=1e-4)


def test_t3_11_config_sync_x_all_five_checkpoints_strict_load(
    checkpoints_dir: Path, results_dir: Path, bhna_config: dict
) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    for seed in bhna_config["seeds"]:
        sd = extract_state_dict(
            torch.load(checkpoints_dir / f"phase1_general_seed{seed}.pt", map_location="cpu", weights_only=False)
        )
        model = BHNASubstrate(bhna_config)
        model.load_state_dict(sd, strict=True)
        res = load_strict_json(results_dir / f"phase1_general_seed{seed}.json")
        assert res["experiment_id"] == bhna_config["experiment_id"]


def test_t3_12_return_acts_x_contiguous_slice_sparsity(bhna_config: dict) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    model = BHNASubstrate(bhna_config)
    gmask = model.get_general_mask()
    ga_end = general_end(bhna_config)
    out, acts = model(torch.randn(10, 26), mask=gmask, return_acts=True)
    assert out.shape == (10, 4)

    acts_list = acts if isinstance(acts, (list, tuple)) else [acts]
    assert len(acts_list) >= 1
    for layer_acts in acts_list:
        assert layer_acts.shape[-1] == int(bhna_config["model"]["d_substrate"])
        assert torch.all(layer_acts[..., ga_end:] == 0.0)
        assert torch.count_nonzero(layer_acts[..., :ga_end]).item() > 0


def test_t3_13_saved_checkpoints_x_phase3_freeze_readiness(
    checkpoints_dir: Path, bhna_config: dict
) -> None:
    import torch
    from bhna.substrate import BHNASubstrate

    ga_end = general_end(bhna_config)
    s_start, s_end = slice_bounds(bhna_config)["S1_priv"]

    for seed in bhna_config["seeds"]:
        sd = extract_state_dict(
            torch.load(checkpoints_dir / f"phase1_general_seed{seed}.pt", map_location="cpu", weights_only=False)
        )
        model = BHNASubstrate(bhna_config)
        model.load_state_dict(sd, strict=True)
        model.freeze_phase1()
        s_mask = model.get_slice_mask(s_start, s_end)
        model.set_trainable_mask(s_mask)

        w1_before = model.layers[0].W1[:ga_end].detach().clone()
        stem_before = model.input_stem.weight.detach().clone()
        norm_before = model.layers[0].norm.weight.detach().clone()

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
        opt.zero_grad()
        model(torch.randn(8, 26), mask=(model.get_general_mask() + s_mask).clamp(max=1.0)).pow(2).sum().backward()
        opt.step()

        assert torch.allclose(model.layers[0].W1[:ga_end], w1_before, rtol=0.0, atol=0.0)
        assert torch.allclose(model.input_stem.weight, stem_before, rtol=0.0, atol=0.0)
        assert torch.allclose(model.layers[0].norm.weight, norm_before, rtol=0.0, atol=0.0)


def test_t3_14_specialist_single_op_encoding_x_saved_substrate_readout(
    checkpoints_dir: Path, results_dir: Path, bhna_config: dict
) -> None:
    import torch
    from bhna.data import NONE_OP, apply_op, encode_sample
    from bhna.substrate import BHNASubstrate

    sd = extract_state_dict(
        torch.load(checkpoints_dir / "phase1_general_seed0.pt", map_location="cpu", weights_only=False)
    )
    model = BHNASubstrate(bhna_config)
    model.load_state_dict(sd, strict=True)
    model.eval()
    gmask = model.get_general_mask()

    torch.manual_seed(99)
    n = 256
    x = torch.randn(n, 4)
    ops = torch.randint(0, 6, (n,))
    p1 = torch.randn(n, 4)
    p1 = p1 / torch.linalg.norm(p1, dim=-1, keepdim=True).clamp(min=1e-6) * 0.6
    none_ops = torch.full((n,), NONE_OP, dtype=torch.long)

    x_enc = encode_sample(x, ops, p1, none_ops, torch.zeros_like(p1))
    y_true = torch.stack([apply_op(int(ops[i]), x[i], p1[i]) for i in range(n)], dim=0)
    with torch.no_grad():
        y_pred = model(x_enc, mask=gmask)

    assert y_pred.shape == (n, 4)
    assert torch.isfinite(y_pred).all()
    r2_val = compute_r2(y_pred, y_true)
    assert math.isfinite(r2_val)

    reported = load_strict_json(results_dir / "phase1_general_seed0.json")
    assert r2_val >= 0.95


def test_t3_15_shrunk_calibration_splits_x_leakage_and_loader_consistency(
    bhna_config: dict,
) -> None:
    from bhna.data import get_cyclic_splits, make_dataloaders, verify_no_algebraic_leakage

    for fam_offsets, expected_counts in (((1, 2), (12, 18)), ((1,), (6, 24))):
        fam, held = get_cyclic_splits(fam_offsets)
        assert (len(fam), len(held)) == expected_counts

        res = verify_no_algebraic_leakage(familiar_offsets=fam_offsets, n_probes=16, seed=0)
        assert isinstance(res, dict)

        cfg = _small_cfg(bhna_config, n_train=64, n_eval=32, batch_size=16)
        cfg["data"]["familiar_offsets"] = list(fam_offsets)
        cfg["data"]["heldout_offsets"] = [d for d in (1, 2, 3, 4, 5) if d not in fam_offsets]
        loaders = make_dataloaders(0, cfg)
        assert len(list(loaders["familiar"])) == 2
        assert len(list(loaders["heldout"])) == 2
