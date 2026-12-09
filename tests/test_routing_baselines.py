"""Tests for Amendment A6 learned-routing baselines."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
import yaml

from bhna.dense_control import VERDICT_LABELS, a2_verdict
from bhna.freeze import assert_parent_state, capture_parent_state
from bhna.routing_baselines import FusionE2, SubstrateMoE, train_routed
from bhna.specialists import Specialist
from bhna.substrate import BHNASubstrate

ROOT = Path(__file__).resolve().parents[1]
TINY_CFG = {"epochs": 2, "n_train": 64, "n_eval": 32, "checkpoints": (1, 2)}


def _synthetic_masks() -> dict[str, torch.Tensor]:
    u = torch.zeros(160, dtype=torch.bool)
    u[0:64] = True
    g1 = torch.zeros(160, dtype=torch.bool)
    g1[64:112] = True
    g2 = torch.zeros(160, dtype=torch.bool)
    g2[112:160] = True
    return {"U": u, "G1": g1, "G2": g2}


def _make_substrate() -> BHNASubstrate:
    cfg = yaml.safe_load((ROOT / "configs" / "bhna_v1.yaml").read_text())
    torch.manual_seed(0)
    sub = BHNASubstrate(cfg)
    with torch.no_grad():
        sub.alpha_V.zero_()
        sub.alpha_H.zero_()
    return sub


def _load_03g():
    path = ROOT / "scripts" / "03g_routing_baselines.py"
    spec = importlib.util.spec_from_file_location("routing_03g", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("top_k", [1, 2])
def test_row_mask_and_forward_equivalence(top_k: int) -> None:
    sub = _make_substrate()
    masks = _synthetic_masks()
    moe = SubstrateMoE(sub, masks, seed=0, top_k=top_k)
    moe.eval()
    enc = torch.randn(10, 26)
    _, idx, gates = moe.route(enc)
    rm = moe.row_mask(enc)

    assert rm.shape == (10, 512)
    assert torch.equal(rm[:, :160], torch.ones(10, 160))
    assert torch.equal(rm[:, 400:], torch.zeros(10, 112))
    if top_k == 2:
        assert torch.allclose(gates.sum(dim=-1), torch.ones(10), atol=1e-6)

    for row in range(10):
        chosen = set(idx[row].tolist())
        for k in range(6):
            sl = rm[row, 160 + 40 * k : 200 + 40 * k]
            if k in chosen:
                pos = idx[row].tolist().index(k)
                assert torch.allclose(sl, torch.full((40,), gates[row, pos].item()), atol=1e-6)
            else:
                assert torch.equal(sl, torch.zeros(40))

    out_moe = moe(enc)
    out_sub = sub(enc, mask=rm)
    assert torch.allclose(out_moe, out_sub, atol=1e-6)


def test_training_freeze_and_router_grad() -> None:
    sub = _make_substrate()
    masks = _synthetic_masks()
    moe = SubstrateMoE(sub, masks, seed=0, top_k=1)

    enc = torch.randn(16, 26)
    loss = moe(enc).pow(2).mean() + 0.01 * moe.aux_loss(enc)
    loss.backward()
    assert moe.router.weight.grad is not None
    assert moe.router.weight.grad.abs().sum().item() > 0.0
    moe.zero_grad(set_to_none=True)

    parent = capture_parent_state(moe)
    ckpts: list[int] = []

    def on_ckpt(ep: int, metrics: dict, state: dict) -> None:
        ckpts.append(ep)
        assert "routing_purity" in metrics

    records = train_routed(
        moe,
        seed=0,
        device="cpu",
        on_checkpoint=on_ckpt,
        arm_index=0,
        aux_coef=0.01,
        log=lambda _: None,
        _test_config=TINY_CFG,
    )
    assert ckpts == [1, 2]
    assert len(records) == 2
    assert_parent_state(moe, parent, masks=moe.allowed_masks(), stage="post-test")


def test_aux_loss_uniform_equals_one() -> None:
    sub = _make_substrate()
    masks = _synthetic_masks()
    moe = SubstrateMoE(sub, masks, seed=0, top_k=1)
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.bias.zero_()
        # Set distinct tiny biases? No, with equal logits softmax is 1/6,
        # but argmax would pick 0. Instead, make 6 rows each pick a distinct expert
        # with nearly uniform probs, or test exact uniform probs + balanced top-1:
        # Use 6 distinct one-hot-like inputs with tiny weight so probs ~ 1/6.
        moe.router.weight[:, :6] = torch.eye(6) * 1e-4
    enc = torch.zeros(6, 26)
    enc[:, :6] = torch.eye(6)
    aux = moe.aux_loss(enc)
    assert torch.allclose(aux, torch.tensor(1.0), atol=1e-4)


def test_routing_purity_perfect_separation() -> None:
    sub = _make_substrate()
    masks = _synthetic_masks()
    moe = SubstrateMoE(sub, masks, seed=0, top_k=1)
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.bias.zero_()
        moe.router.weight[:, :6] = torch.eye(6) * 10.0
    enc_by_op = {}
    for op in range(6):
        x = torch.zeros(8, 26)
        x[:, op] = 1.0
        enc_by_op[op] = x
    assert moe.routing_purity(enc_by_op) == pytest.approx(1.0)


def test_fusion_e2_mean_and_frozen_specialists() -> None:
    masks = _synthetic_masks()
    specs = {op: Specialist(_make_substrate(), masks, op, seed=0) for op in range(6)}
    fusion = FusionE2(specs)
    enc = torch.randn(8, 26)
    with torch.no_grad():
        expected = torch.stack([specs[op](enc) for op in range(6)], dim=0).mean(dim=0)
        actual = fusion(enc)
    assert torch.allclose(actual, expected, atol=1e-6)

    parent = capture_parent_state(fusion)
    train_routed(
        fusion,
        seed=0,
        device="cpu",
        on_checkpoint=lambda *_: None,
        arm_index=2,
        aux_coef=0.0,
        log=lambda _: None,
        _test_config=TINY_CFG,
    )
    assert_parent_state(fusion, parent, masks=fusion.allowed_masks(), stage="fusion-post")


def test_verdict_relabeling_four_cases() -> None:
    mod = _load_03g()
    cases = [
        ({"mean": -0.2, "ci90": (-0.3, -0.1), "p_one_sided": 0.01}, "Specialists better"),
        ({"mean": 0.0, "ci90": (-0.05, 0.05), "p_one_sided": 0.5}, "Equivalent"),
        ({"mean": 0.2, "ci90": (0.1, 0.3), "p_one_sided": 0.99}, "MoE better"),
        ({"mean": -0.05, "ci90": (-0.2, 0.1), "p_one_sided": 0.2}, "Inconclusive"),
    ]
    for stats, expected in cases:
        raw = a2_verdict(stats)
        assert raw in VERDICT_LABELS
        assert mod.relabel_a6_verdict(raw) == expected


def test_build_summary_skip_comparators(tmp_path: Path):
    mod = _load_03g()
    records = {
        "moe_top1": {
            s: {
                "depths": {str(d): {"log10_fvu": -2.5 + 0.05 * d} for d in mod.DEPTHS},
                "slope": 0.1,
                "routing_purity": 0.6,
                "active_units": 200,
                "trainable_params": 1000,
            }
            for s in (5, 6)
        }
    }
    summary = mod.build_summary(
        records,
        [5, 6],
        a4_dir=tmp_path / "missing_a4",
        a1_dir=tmp_path / "missing_a1",
        skip_comparators=True,
    )
    assert summary["seeds"] == [5, 6]
    assert "moe_top1" in summary["arms"]
    assert summary["contrasts"] == {}
    assert summary["primary_verdict"] == {}
