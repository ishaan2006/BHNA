"""Tests for Amendment A8 in-context operation inference and the A9 jointly fine-tuned variant.

Random-init substrates from configs/bhna_v1.yaml and synthetic masks; no checkpoints are read.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from bhna.chain_eval import DEPTHS
from bhna.data import NONE_OP, apply_op, encode_sample
from bhna.dense_control import VERDICT_LABELS, DenseControl
from bhna.freeze import assert_parent_state, capture_parent_state
from bhna.incontext import (
    BACKEND_LR,
    LR,
    DemoInferrer,
    ICModel,
    InputIC,
    SpecIC,
    _build_optimizer_and_scheduler,
    encode_soft,
    eval_ic,
    make_demos,
    train_ic,
)
from bhna.routing_baselines import SubstrateMoE
from bhna.specialists import ALLOCATION_A4, Specialist
from bhna.substrate import BHNASubstrate

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "bhna_v1.yaml"
SCRIPT_PATH = ROOT / "scripts" / "05_incontext.py"
BACKEND_KINDS = ("dense", "moe", "spec")
# Final train loss of the pre-A9 (A8) train_ic on _fixture_backend(kind), epochs=2, n_train=32, k=4, seed 0.
GOLDEN_PRE_A9_LOSS = {"dense": 1.0751436948776245, "moe": 1.0686724185943604, "spec": 1.0580283403396606}


def _synthetic_masks() -> dict[str, torch.Tensor]:
    u = torch.zeros(160, dtype=torch.bool)
    u[0:64] = True
    g1 = torch.zeros(160, dtype=torch.bool)
    g1[64:112] = True
    g2 = torch.zeros(160, dtype=torch.bool)
    g2[112:160] = True
    return {"U": u, "G1": g1, "G2": g2}


def _substrate() -> BHNASubstrate:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    torch.manual_seed(0)
    sub = BHNASubstrate(cfg)
    with torch.no_grad():
        sub.alpha_V.zero_()
        sub.alpha_H.zero_()
    return sub


def _load_script():
    spec = importlib.util.spec_from_file_location("incontext_05_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Encodings and demonstrations
# ---------------------------------------------------------------------------

def test_encode_soft_matches_encode_sample_for_onehot() -> None:
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(32, 4, generator=gen)
    p = torch.randn(32, 4, generator=gen) * 0.5
    ops = torch.randint(0, 6, (32,), generator=gen)
    q = F.one_hot(ops, num_classes=6).to(torch.float32)

    enc_soft = encode_soft(x, q, p)
    enc_ref = encode_sample(x, ops, p, NONE_OP, torch.zeros_like(p))
    assert enc_soft.shape == (32, 26)
    assert torch.equal(enc_soft, enc_ref)


def test_encode_soft_layout_for_soft_code() -> None:
    x = torch.randn(5, 4)
    p = torch.randn(5, 4)
    q = torch.softmax(torch.randn(5, 6), dim=-1)
    enc = encode_soft(x, q, p)
    assert torch.equal(enc[:, :4], x)
    assert torch.equal(enc[:, 4:10], q)
    assert torch.equal(enc[:, 10], torch.zeros(5))
    assert torch.equal(enc[:, 11:15], p)
    assert torch.equal(enc[:, 15:21], torch.zeros(5, 6))
    assert torch.equal(enc[:, 21], torch.ones(5))
    assert torch.equal(enc[:, 22:26], torch.zeros(5, 4))


def test_make_demos_deterministic_correct_and_draw_order() -> None:
    ops = torch.tensor([0, 3, 5, 2], dtype=torch.long)
    k = 3
    d1 = make_demos(ops, k, torch.Generator().manual_seed(7))
    d2 = make_demos(ops, k, torch.Generator().manual_seed(7))
    d3 = make_demos(ops, k, torch.Generator().manual_seed(8))
    assert d1.shape == (4, k, 12)
    assert torch.equal(d1, d2)
    assert not torch.equal(d1, d3)

    # All x draws come first in (row, demo) order, then all p draws.
    gen = torch.Generator().manual_seed(7)
    x_ref = torch.randn((4 * k, 4), generator=gen, dtype=torch.float32)
    assert torch.equal(d1[:, :, :4].reshape(-1, 4), x_ref)

    for b in range(4):
        for i in range(k):
            x = d1[b, i, :4]
            p = d1[b, i, 4:8]
            y = d1[b, i, 8:]
            expected = apply_op(int(ops[b]), x, p)
            assert torch.allclose(y, expected, atol=1e-6), (b, i)


# ---------------------------------------------------------------------------
# Front end
# ---------------------------------------------------------------------------

def test_demo_inferrer_shape_softmax_and_determinism() -> None:
    gen = torch.Generator().manual_seed(2)
    demos = make_demos(torch.randint(0, 6, (10,), generator=gen), 4, gen)

    inf_a = DemoInferrer(seed=3)
    inf_b = DemoInferrer(seed=3)
    inf_c = DemoInferrer(seed=4)
    q = inf_a(demos)
    assert q.shape == (10, 6)
    assert torch.allclose(q.sum(dim=-1), torch.ones(10), atol=1e-6)
    assert bool((q >= 0).all())

    sa, sb, sc = inf_a.state_dict(), inf_b.state_dict(), inf_c.state_dict()
    assert all(torch.equal(sa[key], sb[key]) for key in sa)
    assert any(not torch.equal(sa[key], sc[key]) for key in sa)


def test_demo_inferrer_is_permutation_invariant_over_demos() -> None:
    gen = torch.Generator().manual_seed(5)
    demos = make_demos(torch.randint(0, 6, (6,), generator=gen), 4, gen)
    inferrer = DemoInferrer(seed=0)
    perm = torch.tensor([2, 0, 3, 1])
    assert torch.allclose(inferrer(demos), inferrer(demos[:, perm]), atol=1e-6)


def test_demo_inferrer_init_does_not_consume_global_rng() -> None:
    torch.manual_seed(0)
    before = torch.rand(1)
    torch.manual_seed(0)
    DemoInferrer(seed=5)
    after = torch.rand(1)
    assert torch.equal(before, after)


# ---------------------------------------------------------------------------
# Back ends
# ---------------------------------------------------------------------------

def test_spec_ic_one_hot_equals_chosen_specialist_and_mixes_linearly() -> None:
    masks = _synthetic_masks()
    specs = {
        op: Specialist(_substrate(), masks, op, seed=0, private=ALLOCATION_A4[op]) for op in range(6)
    }
    spec_ic = SpecIC(specs)
    gen = torch.Generator().manual_seed(9)
    x = torch.randn(8, 4, generator=gen)
    p = torch.randn(8, 4, generator=gen) * 0.5

    with torch.no_grad():
        for k in range(6):
            q = F.one_hot(torch.full((8,), k, dtype=torch.long), num_classes=6).to(torch.float32)
            out = spec_ic(x, p, q)
            ref = specs[k](encode_sample(x, k, p, NONE_OP, torch.zeros_like(p)))
            assert torch.allclose(out, ref, atol=1e-6), k

        q_mix = torch.zeros(8, 6)
        q_mix[:, 0] = 0.3
        q_mix[:, 1] = 0.7
        out_mix = spec_ic(x, p, q_mix)
        ref0 = specs[0](encode_sample(x, 0, p, NONE_OP, torch.zeros_like(p)))
        ref1 = specs[1](encode_sample(x, 1, p, NONE_OP, torch.zeros_like(p)))
        assert torch.allclose(out_mix, 0.3 * ref0 + 0.7 * ref1, atol=1e-6)


def test_spec_ic_requires_all_six_ops() -> None:
    masks = _synthetic_masks()
    specs = {op: Specialist(_substrate(), masks, op, seed=0) for op in range(5)}
    with pytest.raises(ValueError):
        SpecIC(specs)


def test_icmodel_freezes_backend_and_training_updates_only_inferrer() -> None:
    masks = _synthetic_masks()
    backend = InputIC(DenseControl(_substrate(), masks, seed=0))
    model = ICModel(DemoInferrer(seed=0), backend)
    assert all(not prm.requires_grad for prm in model.backend.parameters())

    backend_before = capture_parent_state(model.backend)
    inferrer_before = {key: val.clone() for key, val in model.inferrer.state_dict().items()}
    logs: list[str] = []
    out = train_ic(model, 0, "cpu", epochs=1, n_train=64, k=4, log=logs.append)

    assert out["updates"] == 2  # 6 * 64 = 384 queries -> 2 batches of at most 256
    assert math.isfinite(out["final_train_loss"])
    assert len(logs) == 1
    assert_parent_state(model.backend, backend_before, stage="test: backend frozen")
    changed = [
        key for key, val in model.inferrer.state_dict().items() if not torch.equal(val, inferrer_before[key])
    ]
    assert changed, "inferrer parameters must change during training"


def test_train_ic_test_config_overrides_and_rejects_unknown_keys() -> None:
    masks = _synthetic_masks()
    model = ICModel(DemoInferrer(seed=0), InputIC(DenseControl(_substrate(), masks, seed=0)))
    out = train_ic(model, 0, "cpu", _test_config={"epochs": 1, "n_train": 16, "k": 2}, log=lambda _m: None)
    assert out["updates"] == 1  # 6 * 16 = 96 queries fit in one batch
    with pytest.raises(ValueError):
        train_ic(model, 0, "cpu", _test_config={"checkpoints": (1,)}, log=lambda _m: None)


def test_train_ic_is_deterministic_for_fixed_seed() -> None:
    masks = _synthetic_masks()

    def run() -> dict[str, torch.Tensor]:
        model = ICModel(DemoInferrer(seed=0), InputIC(DenseControl(_substrate(), masks, seed=0)))
        train_ic(model, 0, "cpu", epochs=1, n_train=32, k=4, log=lambda _m: None)
        return {key: val.clone() for key, val in model.inferrer.state_dict().items()}

    first, second = run(), run()
    assert all(torch.equal(first[key], second[key]) for key in first)


def test_eval_ic_returns_required_keys_on_tiny_config() -> None:
    masks = _synthetic_masks()
    model = ICModel(DemoInferrer(seed=0), InputIC(DenseControl(_substrate(), masks, seed=0)))
    ev = eval_ic(model, seed=0, n_eval=64)

    assert {"k", "n_eval", "op_accuracy", "op_accuracy_mean", "per_op_r2", "depths", "slope"} <= set(ev)
    assert set(ev["op_accuracy"]) == {str(op) for op in range(6)}
    assert set(ev["per_op_r2"]) == {str(op) for op in range(6)}
    assert set(ev["depths"]) == {str(d) for d in DEPTHS}
    for entry in ev["depths"].values():
        assert {"r2", "fvu", "log10_fvu"} <= set(entry)
    assert all(0.0 <= acc <= 1.0 for acc in ev["op_accuracy"].values())
    assert math.isfinite(ev["slope"])


# ---------------------------------------------------------------------------
# CLI helpers: verdict relabel and summary structure
# ---------------------------------------------------------------------------

def test_verdict_relabel_covers_all_labels() -> None:
    mod = _load_script()
    assert mod.relabel_a8_verdict("Specialization beyond capacity") == "Specialists better"
    assert mod.relabel_a8_verdict("Capacity explains the A1 gain") == "Equivalent"
    assert mod.relabel_a8_verdict("Dense better") == "Comparator better"
    assert mod.relabel_a8_verdict("Inconclusive") == "Inconclusive"
    assert set(VERDICT_LABELS) == {
        "Specialization beyond capacity",
        "Capacity explains the A1 gain",
        "Dense better",
        "Inconclusive",
    }
    with pytest.raises(ValueError):
        mod.relabel_a8_verdict("Not a label")


def _fake_record(arm: str, seed: int, depth_values: dict[int, float], acc: float) -> dict:
    return {
        "arm": arm,
        "seed": seed,
        "updates": 10,
        "depths": {str(d): {"log10_fvu": v, "r2": 0.5, "fvu": 0.5} for d, v in depth_values.items()},
        "slope": 0.1,
        "op_accuracy": {str(op): acc for op in range(6)},
        "op_accuracy_mean": acc,
        "per_op_r2": {str(op): 0.9 for op in range(6)},
    }


def test_build_summary_structure_contrasts_and_verdicts() -> None:
    mod = _load_script()
    base = {2: -2.0, 3: -2.1, 4: -2.2, 6: -2.4, 8: -2.6}
    seeds = [0, 1, 2]
    records = {
        "spec_ic": {s: _fake_record("spec_ic", s, {d: v - 0.01 * s for d, v in base.items()}, 0.9) for s in seeds},
        "dense_ic": {s: _fake_record("dense_ic", s, {d: v + 0.5 for d, v in base.items()}, 0.8) for s in seeds},
        "moe_ic": {s: _fake_record("moe_ic", s, dict(base), 0.7) for s in seeds},
    }
    oracles = {arm: {s: {str(d): v for d, v in base.items()} for s in seeds} for arm in records}

    summary = mod.build_summary(records, oracles, git_sha="test", k=4, epochs=1, n_train=8, tiny=True)

    spec_minus_dense = summary["contrasts_log10_fvu"]["spec_ic_minus_dense_ic"]
    assert spec_minus_dense["seeds"] == seeds
    assert spec_minus_dense["2"]["mean"] == pytest.approx(-0.51, abs=1e-9)
    verdict = summary["primary_verdict"]["spec_ic_minus_dense_ic"]["2"]
    assert verdict["raw_verdict"] == "Specialization beyond capacity"
    assert verdict["verdict"] == "Specialists better"

    moe_verdict = summary["primary_verdict"]["spec_ic_minus_moe_ic"]["8"]
    assert moe_verdict["verdict"] == "Equivalent"  # paired differences are small and the CI lies inside +-0.1

    cost = summary["cost_of_inference_log10_fvu"]
    assert cost["moe_ic"]["2"]["mean"] == pytest.approx(0.0, abs=1e-12)
    assert summary["arms"]["spec_ic"]["op_accuracy_mean"]["mean"] == pytest.approx(0.9)


def test_build_summary_single_seed_has_no_verdict() -> None:
    mod = _load_script()
    base = {2: -2.0, 3: -2.1, 4: -2.2, 6: -2.4, 8: -2.6}
    records = {
        "spec_ic": {0: _fake_record("spec_ic", 0, base, 0.9)},
        "dense_ic": {0: _fake_record("dense_ic", 0, base, 0.8)},
    }
    oracles = {arm: {0: {str(d): v for d, v in base.items()}} for arm in records}
    summary = mod.build_summary(records, oracles, git_sha="test", k=4, epochs=1, n_train=8, tiny=True)
    assert summary["primary_verdict"]["spec_ic_minus_dense_ic"]["2"]["verdict"] is None


# ---------------------------------------------------------------------------
# A9: jointly fine-tuned back ends
# ---------------------------------------------------------------------------

def _fixture_backend(kind: str) -> nn.Module:
    """Random-init back end of the given kind, as in the A8 fixtures (substrate seeded 0)."""
    masks = _synthetic_masks()
    if kind == "dense":
        return InputIC(DenseControl(_substrate(), masks, seed=0))
    if kind == "moe":
        return InputIC(SubstrateMoE(_substrate(), masks, seed=0, top_k=1))
    if kind == "spec":
        return SpecIC({op: Specialist(_substrate(), masks, op, seed=0, private=ALLOCATION_A4[op]) for op in range(6)})
    raise ValueError(kind)


def test_default_train_ic_matches_pre_a9_golden_loss() -> None:
    # The A8 path must not change numerically: the loss below was recorded from the code before A9.
    for kind in BACKEND_KINDS:
        model = ICModel(DemoInferrer(seed=0), _fixture_backend(kind))
        out = train_ic(model, 0, "cpu", _test_config={"epochs": 2, "n_train": 32, "k": 4}, log=lambda _m: None)
        assert out["updates"] == 2
        assert out["final_train_loss"] == pytest.approx(GOLDEN_PRE_A9_LOSS[kind], rel=1e-6), kind


def test_default_optimizer_is_single_group_at_inferrer_lr() -> None:
    model = ICModel(DemoInferrer(seed=0), _fixture_backend("dense"))
    optimizer, _ = _build_optimizer_and_scheduler(model, finetune=False, backend_lr=BACKEND_LR, epochs=4)
    assert len(optimizer.param_groups) == 1
    assert optimizer.param_groups[0]["lr"] == LR == 0.003
    assert optimizer.param_groups[0]["weight_decay"] == 0.0
    assert {id(p) for p in optimizer.param_groups[0]["params"]} == {id(p) for p in model.inferrer.parameters()}


def test_spec_ic_allowed_masks_cover_each_specialists_private_slice() -> None:
    masks = _synthetic_masks()
    specs = {op: Specialist(_substrate(), masks, op, seed=0, private=ALLOCATION_A4[op]) for op in range(6)}
    spec_ic = SpecIC(specs)
    allowed = spec_ic.allowed_masks()
    n_layers = len(specs[0].substrate.layers)
    assert len(allowed) == 6 * 3 * n_layers
    for op in range(6):
        for name, mask in specs[op].allowed_masks().items():
            assert torch.equal(allowed[f"specialists.{op}.{name}"], mask)
        start, end = ALLOCATION_A4[op]
        rows = allowed[f"specialists.{op}.substrate.layers.0.b1"]
        assert int(rows.sum()) == end - start
        assert bool(rows[start:end].all())


@pytest.mark.parametrize("kind", BACKEND_KINDS)
def test_backend_allowed_masks_use_icmodel_parameter_names(kind: str) -> None:
    model = ICModel(DemoInferrer(seed=0), _fixture_backend(kind), finetune=True)
    masks = model.backend_allowed_masks()
    named = dict(model.named_parameters())
    assert masks and set(masks) <= set(named)
    assert all(name.startswith("backend.") for name in masks)
    for name, mask in masks.items():
        assert mask.dtype == torch.bool
        assert tuple(mask.shape) == tuple(named[name].shape), name
    if kind == "dense":
        assert not any("router" in name for name in masks)
    if kind == "moe":
        assert {"backend.model.router.weight", "backend.model.router.bias"} <= set(masks)
    if kind == "spec":
        assert "backend.specialists.5.substrate.layers.1.W2" in masks
    frozen = ICModel(DemoInferrer(seed=0), _fixture_backend(kind))
    assert set(frozen.backend_allowed_masks()) == set(masks)
    assert all(not prm.requires_grad for prm in frozen.backend.parameters())


@pytest.mark.parametrize("kind", BACKEND_KINDS)
def test_finetune_requires_grad_only_on_allowed_backend_params(kind: str) -> None:
    model = ICModel(DemoInferrer(seed=0), _fixture_backend(kind), finetune=True)
    trainable = {name for name, prm in model.backend.named_parameters() if prm.requires_grad}
    assert trainable == {name[len("backend."):] for name in model.backend_allowed_masks()}
    assert all(prm.requires_grad for prm in model.inferrer.parameters())


@pytest.mark.parametrize("kind", BACKEND_KINDS)
def test_finetune_changes_only_allowed_backend_coordinates(kind: str) -> None:
    model = ICModel(DemoInferrer(seed=0), _fixture_backend(kind), finetune=True)
    masks = model._backend_masks_relative()
    before = capture_parent_state(model.backend)
    inferrer_before = {key: val.clone() for key, val in model.inferrer.state_dict().items()}

    out = train_ic(model, 0, "cpu", epochs=1, n_train=32, k=4, log=lambda _m: None, finetune=True)

    assert math.isfinite(out["final_train_loss"])
    assert_parent_state(model.backend, before, masks=masks, stage="test: allowed coordinates only")
    for name, prm in model.backend.named_parameters():
        if name in masks:
            diff = prm.detach() != before[name]
            assert not bool((diff & ~masks[name]).any()), name
            assert bool(diff.any()), f"allowed parameter {name} never changed"
        else:
            assert torch.equal(prm.detach(), before[name]), f"frozen parameter changed: {name}"
    assert any(
        not torch.equal(val, inferrer_before[key]) for key, val in model.inferrer.state_dict().items()
    ), "inferrer must train in finetune mode"


def test_finetune_grad_hooks_are_removed_after_training() -> None:
    model = ICModel(DemoInferrer(seed=0), _fixture_backend("dense"), finetune=True)
    hooks_before = {n: len(getattr(p, "_backward_hooks", None) or {}) for n, p in model.backend.named_parameters()}
    train_ic(model, 0, "cpu", _test_config={"epochs": 1, "n_train": 16, "k": 2}, log=lambda _m: None, finetune=True)
    hooks_after = {n: len(getattr(p, "_backward_hooks", None) or {}) for n, p in model.backend.named_parameters()}
    assert hooks_after == hooks_before


def test_finetune_optimizer_has_two_groups_with_a9_lrs_and_cosine_to_zero() -> None:
    model = ICModel(DemoInferrer(seed=0), _fixture_backend("dense"), finetune=True)
    masks = model._backend_masks_relative()
    optimizer, scheduler = _build_optimizer_and_scheduler(
        model, finetune=True, backend_lr=BACKEND_LR, epochs=4, backend_masks=masks
    )
    assert len(optimizer.param_groups) == 2
    inferrer_group, backend_group = optimizer.param_groups
    assert inferrer_group["lr"] == pytest.approx(0.003)
    assert backend_group["lr"] == pytest.approx(0.001)
    assert inferrer_group["weight_decay"] == 0.0 and backend_group["weight_decay"] == 0.0
    params_by_name = dict(model.backend.named_parameters())
    assert {id(p) for p in inferrer_group["params"]} == {id(p) for p in model.inferrer.parameters()}
    assert {id(p) for p in backend_group["params"]} == {id(params_by_name[n]) for n in masks}

    optimizer.step()  # no gradients: a no-op that only orders step() before scheduler.step()
    for _ in range(2):
        scheduler.step()
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([0.0015, 0.0005], rel=1e-6)
    for _ in range(2):
        scheduler.step()
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([0.0, 0.0], abs=1e-12)


def test_train_ic_rejects_finetune_flag_mismatch() -> None:
    model = ICModel(DemoInferrer(seed=0), _fixture_backend("dense"))
    with pytest.raises(ValueError):
        train_ic(model, 0, "cpu", _test_config={"epochs": 1, "n_train": 16, "k": 2}, log=lambda _m: None, finetune=True)
    ft_model = ICModel(DemoInferrer(seed=0), _fixture_backend("dense"), finetune=True)
    with pytest.raises(ValueError):
        train_ic(ft_model, 0, "cpu", _test_config={"epochs": 1, "n_train": 16, "k": 2}, log=lambda _m: None)


def test_resolve_arms_default_paths_and_ic_mapping() -> None:
    mod = _load_script()
    assert mod.resolve_arms(None, finetune=False) == ["spec_ic", "dense_ic", "moe_ic"]
    assert mod.resolve_arms(None, finetune=True) == ["spec_ft", "dense_ft", "moe_ft"]
    assert mod.resolve_arms(["spec_ic", "moe_ic"], finetune=True) == ["spec_ft", "moe_ft"]
    assert mod.resolve_arms(["dense_ft"], finetune=True) == ["dense_ft"]
    with pytest.raises(ValueError):
        mod.resolve_arms(["spec_ft"], finetune=False)
    with pytest.raises(ValueError):
        mod.resolve_arms(["bogus"], finetune=True)
    assert mod.ic_arm("spec_ft") == "spec_ic" and mod.ic_arm("moe_ic") == "moe_ic"
    assert mod.default_paths(False) == (mod.DEFAULT_OUT, mod.DEFAULT_CHECKPOINT_DIR)
    assert mod.DEFAULT_OUT.name == "a8_incontext" and mod.DEFAULT_CHECKPOINT_DIR.name == "a8_incontext"
    assert mod.default_paths(True) == (mod.DEFAULT_OUT_A9, mod.DEFAULT_CHECKPOINT_DIR_A9)
    assert mod.DEFAULT_OUT_A9.name == "a9_finetune" and mod.DEFAULT_CHECKPOINT_DIR_A9.name == "a9_finetune"
    assert mod.build_parser().parse_args([]).out is None


def test_a8_reference_records_exist_under_ic_names() -> None:
    mod = _load_script()
    for seed in (0, 5):
        for ic in ("spec_ic", "dense_ic", "moe_ic"):
            assert (mod.A8_RESULTS_DIR / f"seed{seed}_{ic}.json").exists(), (seed, ic)


def test_run_seed_arm_finetune_saves_trainable_state_only(tmp_path, monkeypatch) -> None:
    mod = _load_script()
    masks = _synthetic_masks()
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    parent_path = tmp_path / "parent.pt"
    parent_path.write_bytes(b"stand-in parent payload for provenance hashing")
    parent = {"config": cfg, "path": parent_path, "sha256": "0" * 64}
    reference = DenseControl(_substrate(), masks, seed=0)
    ref_state = {name: prm.detach().clone() for name, prm in reference.named_parameters()}
    ref_masks = reference.allowed_masks()

    def fake_build_backend(arm, seed):
        assert arm == "dense_ft" and seed == 0
        backend = InputIC(DenseControl(_substrate(), masks, seed=0))
        return backend, {"mask_sha256": "test", "checkpoint_sha256": None}, parent

    monkeypatch.setattr(mod, "build_backend", fake_build_backend)
    rec = mod.run_seed_arm(
        0, "dense_ft", device="cpu", out_dir=tmp_path / "out", checkpoint_dir=tmp_path / "ck",
        queue_dir=tmp_path / "q", k=4, epochs=1, n_train=16, n_eval=32, tiny=True,
    )

    assert rec["arm"] == "dense_ft" and rec["finetune"] is True
    assert rec["experiment_id"] == "bhna_v1_a9_incontext_finetune"
    expected_coords = sum(int(m.sum()) for m in ref_masks.values())
    assert rec["backend_trainable_coordinates"] == expected_coords == 61920
    statuses = [json.loads(p.read_text())["status"] for p in (tmp_path / "q" / "jobs").glob("*/status.json")]
    assert statuses == ["succeeded"]

    data = torch.load(tmp_path / "ck" / "seed0" / "dense_ft.pt", weights_only=False)
    saved = data["backend_trainable_state_dict"]
    assert set(saved) == {f"model.{name}" for name in ref_masks} == set(data["backend_trainable_names"])
    assert set(data["model_state_dict"]) == set(DemoInferrer(seed=0).state_dict())
    for name, mask in ref_masks.items():
        tensor = saved[f"model.{name}"]
        assert tensor.shape == ref_state[name].shape
        outside = ~mask
        assert torch.equal(tensor[outside], ref_state[name][outside]), name


def test_a8_reference_summary_keys_unchanged_without_finetune() -> None:
    mod = _load_script()
    base = {2: -2.0, 3: -2.1, 4: -2.2, 6: -2.4, 8: -2.6}
    seeds = [0, 1]
    records = {"spec_ic": {s: _fake_record("spec_ic", s, base, 0.9) for s in seeds}}
    oracles = {"spec_ic": {s: {str(d): v for d, v in base.items()} for s in seeds}}
    summary = mod.build_summary(records, oracles, git_sha="test", k=4, epochs=1, n_train=8, tiny=True)
    assert set(summary) == {
        "experiment_id", "git_sha", "tiny", "k", "epochs", "n_train", "seeds", "arms",
        "contrasts_log10_fvu", "primary_verdict", "cost_of_inference_log10_fvu",
    }
    assert summary["experiment_id"] == "bhna_v1_a8_incontext"
    assert "op_collapse" not in summary["arms"]["spec_ic"]


def test_build_summary_finetune_verdicts_collapse_and_secondary() -> None:
    mod = _load_script()
    base = {2: -2.0, 3: -2.1, 4: -2.2, 6: -2.4, 8: -2.6}
    seeds = [0, 1, 2]
    records = {
        "spec_ft": {s: _fake_record("spec_ft", s, {d: v - 0.01 * s for d, v in base.items()}, 0.99) for s in seeds},
        "dense_ft": {s: _fake_record("dense_ft", s, {d: v + 0.5 for d, v in base.items()}, 0.8) for s in seeds},
        "moe_ft": {s: _fake_record("moe_ft", s, dict(base), 0.97) for s in seeds},
    }
    a8 = {
        "spec_ic": {s: _fake_record("spec_ic", s, {d: v + 0.1 for d, v in base.items()}, 0.9) for s in seeds},
        "dense_ic": {s: _fake_record("dense_ic", s, dict(base), 0.8) for s in seeds},
        "moe_ic": {s: _fake_record("moe_ic", s, dict(base), 0.7) for s in seeds},
    }
    oracles = {arm: {s: {str(d): v for d, v in base.items()} for s in seeds} for arm in records}

    summary = mod.build_summary(
        records, oracles, git_sha="test", k=4, epochs=1, n_train=8, tiny=True, finetune=True, a8_records=a8,
    )

    assert summary["experiment_id"] == "bhna_v1_a9_incontext_finetune"
    assert summary["finetune"] is True and summary["backend_lr"] == 0.001
    assert set(summary["contrasts_log10_fvu"]) == {"spec_ft_minus_dense_ft", "spec_ft_minus_moe_ft"}
    dense_verdict = summary["primary_verdict"]["spec_ft_minus_dense_ft"]["2"]
    assert dense_verdict["raw_verdict"] == "Specialization beyond capacity"
    assert dense_verdict["verdict"] == "Specialists better"
    assert summary["primary_verdict"]["spec_ft_minus_moe_ft"]["8"]["verdict"] == "Equivalent"

    assert summary["arms"]["dense_ft"]["op_collapse"] == {"threshold": 0.95, "count": 3, "seeds": [0, 1, 2]}
    assert summary["arms"]["spec_ft"]["op_collapse"]["count"] == 0
    assert summary["arms"]["moe_ft"]["op_collapse"]["count"] == 0

    ft_ic = summary["ft_minus_ic_log10_fvu"]
    assert ft_ic["spec_ft"]["a8_arm"] == "spec_ic"
    assert ft_ic["spec_ft"]["2"]["mean"] == pytest.approx(-0.11, abs=1e-9)
    assert ft_ic["dense_ft"]["2"]["mean"] == pytest.approx(0.5, abs=1e-9)
    assert ft_ic["moe_ft"]["2"]["mean"] == pytest.approx(0.0, abs=1e-12)

    cost = summary["cost_of_inference_log10_fvu"]
    assert cost["spec_ft"]["2"]["mean"] == pytest.approx(-0.01, abs=1e-9)
    assert set(cost) == {"spec_ft", "dense_ft", "moe_ft"}


def test_build_summary_finetune_without_a8_reference_skips_secondary() -> None:
    mod = _load_script()
    base = {2: -2.0, 3: -2.1, 4: -2.2, 6: -2.4, 8: -2.6}
    records = {"spec_ft": {0: _fake_record("spec_ft", 0, base, 0.99)}}
    oracles = {"spec_ft": {0: {str(d): v for d, v in base.items()}}}
    summary = mod.build_summary(records, oracles, git_sha="test", k=4, epochs=1, n_train=8, tiny=True, finetune=True)
    assert summary["ft_minus_ic_log10_fvu"] == {}


def test_run_seed_arm_rejects_unknown_arm(tmp_path) -> None:
    mod = _load_script()
    with pytest.raises(ValueError):
        mod.run_seed_arm(
            0, "bogus_arm", device="cpu", out_dir=tmp_path / "o", checkpoint_dir=tmp_path / "c",
            queue_dir=tmp_path / "q", k=4, epochs=1, n_train=16, n_eval=32, tiny=True,
        )
