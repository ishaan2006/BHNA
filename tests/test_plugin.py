"""Tests for Amendment A10 (bhna/plugin.py and scripts/06_plugin.py).

Random-init substrate from configs/bhna_v1.yaml with synthetic masks; no checkpoints are read.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import yaml

from bhna.chain_eval import DEPTHS
from bhna.data import NONE_OP, _sample_params, apply_op, encode_sample
from bhna.dense_control import DenseControl
from bhna.freeze import assert_parent_state, capture_parent_state
from bhna.plugin import (
    L2N_OP,
    MIXED_OPS,
    ARM_SPECS,
    DensePlug,
    DenseStart,
    NewOpSpecialist,
    OldOpRouter,
    SpecPlug,
    _replay_rows,
    _training_rows,
    apply_any,
    apply_l2n,
    a10_verdict,
    encode_any,
    eval_plug,
    l2n_stream,
    make_mixed_chain_sets,
    relabel_verdict,
    train_plug,
)
from bhna.specialist_training import make_atomic_stream
from bhna.specialists import Specialist
from bhna.substrate import BHNASubstrate

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "bhna_v1.yaml"
SCRIPT_06 = REPO_ROOT / "scripts" / "06_plugin.py"
SEED = 3
TINY = {"n_train": 64, "n_replay": 8, "n_atomic_train": 32}


def _quiet(_msg: str) -> None:
    return None


@pytest.fixture(scope="module")
def config() -> dict:
    with open(CONFIG_PATH) as handle:
        return yaml.safe_load(handle)


@pytest.fixture(scope="module")
def parent_state(config) -> dict:
    torch.manual_seed(0)
    sub = BHNASubstrate(config)
    return {k: v.detach().clone() for k, v in sub.state_dict().items()}


@pytest.fixture
def masks() -> dict[str, torch.Tensor]:
    out = {k: torch.zeros(160, dtype=torch.bool) for k in ("U", "G1", "G2")}
    out["U"][0:64] = True
    out["G1"][64:112] = True
    out["G2"][112:160] = True
    return out


def _substrate(config, parent_state) -> BHNASubstrate:
    sub = BHNASubstrate(config)
    sub.load_state_dict(parent_state, strict=True)
    return sub


def _old_specialists(config, parent_state, masks) -> dict[int, Specialist]:
    return {op: Specialist(_substrate(config, parent_state), masks, op, SEED) for op in range(6)}


def _mixed_batch(n: int = 96, seed: int = 21):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 4, generator=gen)
    p = _sample_params(n, 4, 0.25, gen)
    choice = torch.randint(0, len(MIXED_OPS), (n,), generator=gen)
    ops = torch.tensor(MIXED_OPS, dtype=torch.long)[choice]
    assert bool((ops == L2N_OP).any()) and bool((ops < 6).any())
    return x, ops, p


def _expected_old(old: dict[int, Specialist], x, ops, p) -> torch.Tensor:
    out = torch.zeros(x.shape[0], 4)
    with torch.no_grad():
        for k in range(6):
            m = ops == k
            if bool(m.any()):
                out[m] = old[k](encode_sample(x[m], k, p[m], NONE_OP, torch.zeros_like(p[m])))
    return out


def _state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: t.detach().clone() for name, t in module.state_dict().items()}


# ---------------------------------------------------------------------------
# Op 7 semantics and encodings
# ---------------------------------------------------------------------------

def test_apply_l2n_unit_norm_and_zero_row_clamped():
    x = torch.randn(64, 4, generator=torch.Generator().manual_seed(1))
    x[0] = 0.0
    y = apply_l2n(x)
    norms = y.norm(dim=-1)
    assert torch.allclose(norms[1:], torch.ones(63), atol=1e-6)
    assert torch.equal(y[0], torch.zeros(4))  # 0 / 1e-6 = 0
    assert torch.allclose(y[1:], x[1:] / x[1:].norm(dim=-1, keepdim=True))


def test_apply_any_old_ops_match_apply_op_and_op7_is_l2n():
    x, _, p = _mixed_batch(n=24)
    ops = torch.tensor([0, 1, 2, 3, 4, 5, 7, 7] * 3)
    out = apply_any(ops, x, p)
    for i in range(x.shape[0]):
        if int(ops[i]) == 7:
            expected = apply_l2n(x[i])
        else:
            expected = apply_op(int(ops[i]), x[i], p[i])
        assert torch.allclose(out[i], expected, atol=1e-6), f"row {i} op {int(ops[i])}"


def test_encode_any_op7_has_zero_op1_onehot_and_flag_one():
    x, _, p = _mixed_batch(n=16)
    ops = torch.full((16,), L2N_OP, dtype=torch.long)
    enc, flag = encode_any(x, ops, p)
    assert enc.shape == (16, 26) and flag.shape == (16, 1)
    assert torch.equal(enc[:, 4:11], torch.zeros(16, 7))
    assert torch.equal(enc[:, :4], x)
    assert torch.equal(enc[:, 11:15], p)
    assert torch.equal(enc[:, 15:22], torch.nn.functional.one_hot(torch.full((16,), NONE_OP), 7).float())
    assert torch.equal(enc[:, 22:26], torch.zeros(16, 4))
    assert torch.equal(flag, torch.ones(16, 1))


def test_encode_any_old_ops_match_encode_sample_and_flag_zero():
    x, _, p = _mixed_batch(n=24)
    ops = torch.tensor([0, 1, 2, 3, 4, 5] * 4)
    enc, flag = encode_any(x, ops, p)
    expected = encode_sample(x, ops, p, NONE_OP, torch.zeros_like(p))
    assert torch.equal(enc, expected)
    assert torch.equal(flag, torch.zeros(24, 1))


def test_encode_any_rejects_unknown_ops():
    x, _, p = _mixed_batch(n=4)
    for bad in ([0, 1, 6, 7], [0, 1, 2, 8]):
        with pytest.raises(ValueError):
            encode_any(x, torch.tensor(bad), p)


def test_l2n_stream_definition_disjoint_and_deterministic():
    x, p, y = l2n_stream(SEED, "train", 50)
    gen = torch.Generator().manual_seed(SEED * 1_000_003 + 96_000)
    xr = torch.randn((50, 4), generator=gen, dtype=torch.float32)
    pr = _sample_params(50, 4, 0.25, gen)
    assert torch.equal(x, xr) and torch.equal(p, pr)
    assert torch.equal(y, apply_l2n(x))
    x2, p2, y2 = l2n_stream(SEED, "train", 50)
    assert torch.equal(x, x2) and torch.equal(p, p2) and torch.equal(y, y2)
    xv, _, _ = l2n_stream(SEED, "val", 50)
    xe, _, _ = l2n_stream(SEED, "eval", 50)
    assert not torch.equal(x, xv) and not torch.equal(x, xe) and not torch.equal(xv, xe)


def test_mixed_chain_sets_properties_and_determinism():
    sets = make_mixed_chain_sets(SEED)
    assert set(sets) == set(DEPTHS)
    again = make_mixed_chain_sets(SEED)
    for depth in DEPTHS:
        x, ops, params, y = sets[depth]
        assert x.shape == (2000, 4) and ops.shape == (2000, depth)
        assert params.shape == (2000, depth, 4) and y.shape == (2000, 4)
        assert set(torch.unique(ops).tolist()) <= set(MIXED_OPS)
        assert bool((ops == L2N_OP).any(dim=1).all()), f"depth {depth}: a row without op 7"
        if depth > 1:
            assert bool((ops[:, 1:] != ops[:, :-1]).all()), f"depth {depth}: immediate repeat"
        for a, b in zip(sets[depth], again[depth]):
            assert torch.equal(a, b)
    # Endpoints match a step-by-step application for a few rows.
    x, ops, params, y = sets[3]
    for i in range(5):
        cur = x[i].clone()
        for k in range(3):
            op = int(ops[i, k])
            cur = apply_l2n(cur) if op == L2N_OP else apply_op(op, cur, params[i, k])
        assert torch.allclose(cur, y[i], atol=1e-6)


# ---------------------------------------------------------------------------
# Models: initialization, routing and freezing
# ---------------------------------------------------------------------------

def test_new_unit_init_recipe(config, parent_state):
    sub = _substrate(config, parent_state)
    NewOpSpecialist(sub, SEED)
    bound_w1 = 1 / math.sqrt(64)
    bound_w2 = 1 / math.sqrt(512)
    for idx, layer in enumerate(sub.layers):
        parent_w1 = parent_state[f"layers.{idx}.W1"][:160]
        parent_w2 = parent_state[f"layers.{idx}.W2"][:, :160]
        # First 20 new units are exact copies of general rows (W1); 0.1x copies of general columns (W2).
        for r in range(400, 420):
            assert bool((parent_w1 == layer.W1[r]).all(dim=1).any()), f"layer {idx} unit {r} not copied"
        for c in range(400, 420):
            assert bool(((0.1 * parent_w2) == layer.W2[:, c][:, None]).all(dim=0).any()), (
                f"layer {idx} column {c} not a 0.1x copy"
            )
        # Last 20 are fresh draws inside the recipe bounds with zero bias.
        assert float(layer.W1[420:440].detach().abs().max()) <= bound_w1 + 1e-7
        assert torch.equal(layer.b1[420:440], torch.zeros(20))
        assert float(layer.W2[:, 420:440].detach().abs().max()) <= 0.1 * bound_w2 + 1e-9
        # Everything outside units 400:440 keeps the parent values.
        assert torch.equal(layer.W1[:400], parent_state[f"layers.{idx}.W1"][:400])
        assert torch.equal(layer.W1[440:], parent_state[f"layers.{idx}.W1"][440:])
        assert torch.equal(layer.W2[:, :400], parent_state[f"layers.{idx}.W2"][:, :400])
        assert torch.equal(layer.W2[:, 440:], parent_state[f"layers.{idx}.W2"][:, 440:])
    # Deterministic: the same seed yields identical units.
    sub2 = _substrate(config, parent_state)
    NewOpSpecialist(sub2, SEED)
    assert torch.equal(sub.layers[0].W1, sub2.layers[0].W1)


def test_spec_plug_routes_old_ops_to_specialists_and_masks_are_new_units_only(config, parent_state, masks):
    old = _old_specialists(config, parent_state, masks)
    model = SpecPlug(old, NewOpSpecialist(_substrate(config, parent_state), SEED))
    x, ops, p = _mixed_batch()
    out = model(x, ops, p)
    old_rows = ops < 6
    assert torch.equal(out[old_rows], _expected_old(old, x, ops, p)[old_rows])
    masks_new = model.trainable_masks()
    assert set(masks_new) == {f"new_spec.substrate.layers.{i}.{k}" for i in range(2) for k in ("W1", "b1", "W2")}
    for i in range(2):
        w1 = masks_new[f"new_spec.substrate.layers.{i}.W1"]
        assert torch.equal(w1.any(dim=1), torch.arange(512).ge(400) & torch.arange(512).lt(440))
        w2 = masks_new[f"new_spec.substrate.layers.{i}.W2"]
        assert torch.equal(w2.any(dim=0), torch.arange(512).ge(400) & torch.arange(512).lt(440))


def test_spec_plug_rejects_bad_inputs(config, parent_state, masks):
    old = _old_specialists(config, parent_state, masks)
    new = NewOpSpecialist(_substrate(config, parent_state), SEED)
    with pytest.raises(ValueError):
        SpecPlug({k: old[k] for k in range(5)}, new)
    with pytest.raises(ValueError):
        SpecPlug(old, object())  # type: ignore[arg-type]


def test_start_models_match_plug_on_old_rows_and_refuse_op7(config, parent_state, masks):
    old = _old_specialists(config, parent_state, masks)
    x, ops, p = _mixed_batch()
    plug = SpecPlug(old, NewOpSpecialist(_substrate(config, parent_state), SEED))
    router = OldOpRouter(old)
    old_rows = ops < 6
    xo, oo, po = x[old_rows], ops[old_rows], p[old_rows]
    assert torch.equal(plug(xo, oo, po), router(xo, oo, po))
    with pytest.raises(ValueError):
        router(x, ops, p)
    dense = DenseControl(_substrate(config, parent_state), masks, SEED)
    with pytest.raises(ValueError):
        DenseStart(dense)(x, ops, p)


def test_dense_plug_init_keeps_old_rows_equal_to_untouched_dense(config, parent_state, masks):
    x, ops, p = _mixed_batch()
    old_rows = ops < 6
    xo, oo, po = x[old_rows], ops[old_rows], p[old_rows]  # same batch shape for both models
    ref = DenseStart(DenseControl(_substrate(config, parent_state), masks, SEED))(xo, oo, po)
    gated = DensePlug(DenseControl(_substrate(config, parent_state), masks, SEED), "gated", SEED)
    assert torch.equal(gated(xo, oo, po), ref)
    naive = DensePlug(DenseControl(_substrate(config, parent_state), masks, SEED), "naive", SEED)
    assert not torch.equal(naive(xo, oo, po), ref)


def test_dense_plug_rejects_bad_mode(config, parent_state, masks):
    with pytest.raises(ValueError):
        DensePlug(DenseControl(_substrate(config, parent_state), masks, SEED), "sideways", SEED)
    with pytest.raises(ValueError):
        DensePlug(object(), "gated", SEED)  # type: ignore[arg-type]


def test_dense_row_masks_and_trainable_sets(config, parent_state, masks):
    x, ops, p = _mixed_batch()
    gated = DensePlug(DenseControl(_substrate(config, parent_state), masks, SEED), "gated", SEED)
    m = gated.row_mask(ops)
    assert bool((m[ops < 6, :400] == 1).all()) and bool((m[ops < 6, 400:] == 0).all())
    assert bool((m[ops == 7, :440] == 1).all()) and bool((m[ops == 7, 440:] == 0).all())
    tg = gated.trainable_masks()
    assert torch.equal(tg["dense.substrate.layers.0.b1"], torch.arange(512).ge(400) & torch.arange(512).lt(440))
    naive = DensePlug(DenseControl(_substrate(config, parent_state), masks, SEED), "naive", SEED)
    assert bool((naive.row_mask(ops)[:, :440] == 1).all()) and bool((naive.row_mask(ops)[:, 440:] == 0).all())
    tn = naive.trainable_masks()
    assert torch.equal(tn["dense.substrate.layers.1.b1"], torch.arange(512).ge(160) & torch.arange(512).lt(440))
    assert torch.equal(tn["flag_col.weight"], torch.ones(64, 1, dtype=torch.bool))


# ---------------------------------------------------------------------------
# Training: freeze audits, old-op bitwise behaviour, flag column
# ---------------------------------------------------------------------------

def test_spec_plug_old_specialists_bitwise_frozen_and_only_new_units_train(config, parent_state, masks):
    old = _old_specialists(config, parent_state, masks)
    old_states = {k: _state(old[k]) for k in range(6)}
    new = NewOpSpecialist(_substrate(config, parent_state), SEED)
    model = SpecPlug(old, new)
    x, ops, p = _mixed_batch()
    old_rows = ops < 6
    before_old = model(x, ops, p)[old_rows].clone()
    assert torch.equal(before_old, _expected_old(old, x, ops, p)[old_rows])
    new_before = _state(new)

    info = train_plug(model, SEED, "cpu", arm_index=0, epochs=2, log=_quiet, _test_config=TINY)
    assert info["updates"] == 2  # 64 op-7 rows fit in one batch per epoch

    assert torch.equal(model(x, ops, p)[old_rows], before_old)
    for k in range(6):
        for name, value in _state(old[k]).items():
            assert torch.equal(value, old_states[k][name]), f"old specialist {k} changed: {name}"
    after_new = _state(new)
    for i in range(2):
        for key in ("W1", "b1"):
            name = f"substrate.layers.{i}.{key}"
            assert torch.equal(after_new[name][:400], new_before[name][:400]), name
            assert torch.equal(after_new[name][440:], new_before[name][440:]), name
        name = f"substrate.layers.{i}.W2"
        assert torch.equal(after_new[name][:, :400], new_before[name][:, :400]), name
        assert torch.equal(after_new[name][:, 440:], new_before[name][:, 440:]), name
        assert not torch.equal(after_new[f"substrate.layers.{i}.W1"][400:440], new_before[f"substrate.layers.{i}.W1"][400:440])
    for name, value in after_new.items():
        if "layers." not in name:
            assert torch.equal(value, new_before[name]), f"new unit model changed outside layers: {name}"


def test_dense_gated_keeps_old_rows_bitwise_and_naive_changes_them(config, parent_state, masks):
    x, ops, p = _mixed_batch()
    old_rows = ops < 6
    xo, oo, po = x[old_rows], ops[old_rows], p[old_rows]
    ref = DenseStart(DenseControl(_substrate(config, parent_state), masks, SEED))(xo, oo, po)

    gated = DensePlug(DenseControl(_substrate(config, parent_state), masks, SEED), "gated", SEED)
    gated_full_before = gated(x, ops, p).clone()
    gated_old_before = gated(xo, oo, po).clone()
    assert torch.equal(gated_old_before, ref)
    train_plug(gated, SEED, "cpu", arm_index=3, epochs=2, log=_quiet, _test_config=TINY)
    assert torch.equal(gated(xo, oo, po), gated_old_before)  # old-op rows bitwise unchanged
    assert torch.equal(gated(x, ops, p)[old_rows], gated_full_before[old_rows])
    assert not torch.equal(gated(x, ops, p)[~old_rows], gated_full_before[~old_rows])  # op-7 rows learned

    naive = DensePlug(DenseControl(_substrate(config, parent_state), masks, SEED), "naive", SEED)
    naive_before = naive(xo, oo, po).clone()
    train_plug(naive, SEED, "cpu", arm_index=1, epochs=2, log=_quiet, _test_config=TINY)
    assert not torch.equal(naive(xo, oo, po), naive_before)


def test_dense_flag_column_trains_and_is_zero_for_old_rows(config, parent_state, masks):
    model = DensePlug(DenseControl(_substrate(config, parent_state), masks, SEED), "gated", SEED)
    assert torch.equal(model.flag_col.weight, torch.zeros(64, 1))
    train_plug(model, SEED, "cpu", arm_index=3, epochs=2, log=_quiet, _test_config=TINY)
    assert float(model.flag_col.weight.detach().abs().sum()) > 0.0
    enc, flag = encode_any(torch.randn(4, 4), torch.tensor([0, 1, 2, 3]), torch.zeros(4, 4))
    assert torch.equal(model.flag_col(flag), torch.zeros(4, 64))


@pytest.mark.parametrize("kind", ["spec", "dense_gated", "dense_naive"])
def test_freeze_audit_only_masked_coordinates_change(config, parent_state, masks, kind):
    if kind == "spec":
        model = SpecPlug(_old_specialists(config, parent_state, masks), NewOpSpecialist(_substrate(config, parent_state), SEED))
        arm_index = 0
    else:
        mode = "gated" if kind == "dense_gated" else "naive"
        model = DensePlug(DenseControl(_substrate(config, parent_state), masks, SEED), mode, SEED)
        arm_index = 3 if mode == "gated" else 1
    masks_t = model.trainable_masks()
    before = capture_parent_state(model)
    train_plug(model, SEED, "cpu", arm_index=arm_index, epochs=1, log=_quiet, _test_config=TINY)
    assert_parent_state(model, before, masks=masks_t, stage="test end")
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == set(masks_t), "requires_grad must match the trainable masks exactly"
    after = dict(model.named_parameters())
    for name, value in before.items():
        if name not in masks_t:
            assert torch.equal(after[name].detach(), value), f"unmasked parameter changed: {name}"


def test_train_plug_rejects_bad_arguments(config, parent_state, masks):
    model = DensePlug(DenseControl(_substrate(config, parent_state), masks, SEED), "gated", SEED)
    with pytest.raises(ValueError):
        train_plug(model, SEED, "cpu", arm_index=-1, log=_quiet)
    with pytest.raises(ValueError):
        train_plug(model, SEED, "cpu", arm_index=0, epochs=0, log=_quiet)
    with pytest.raises(ValueError):
        train_plug(model, SEED, "cpu", arm_index=0, log=_quiet, _test_config={"bogus": 1})


def test_replay_rows_are_exact_prefix_of_each_old_stream():
    x, p, ops, y = _replay_rows(SEED, 60000, 3000)
    assert x.shape == (18000, 4) and p.shape == (18000, 4) and ops.shape == (18000,) and y.shape == (18000, 4)
    for op in range(6):
        enc, target = make_atomic_stream(op, SEED, "train", 60000)
        block = slice(op * 3000, (op + 1) * 3000)
        assert torch.equal(x[block], enc[:3000, :4])
        assert torch.equal(p[block], enc[:3000, 11:15])
        assert torch.equal(y[block], target[:3000])
        assert bool((ops[block] == op).all())


def test_training_rows_composition_for_replay_and_naive():
    cfg = {"n_train": 64, "n_replay": 8, "n_atomic_train": 32}
    x, p, ops, y = _training_rows(SEED, replay=False, cfg=cfg)
    assert x.shape[0] == 64 and bool((ops == L2N_OP).all())
    x, p, ops, y = _training_rows(SEED, replay=True, cfg=cfg)
    assert x.shape[0] == 64 + 6 * 8
    assert int((ops == L2N_OP).sum()) == 64
    assert sorted(set(ops[64:].tolist())) == list(range(6))


def test_eval_plug_returns_json_serializable_record(config, parent_state, masks):
    model = SpecPlug(_old_specialists(config, parent_state, masks), NewOpSpecialist(_substrate(config, parent_state), SEED))
    rec = eval_plug(model, SEED, n_new_eval=32, n_atomic_eval=32, mixed_sets=make_mixed_chain_sets(SEED))
    assert set(rec) == {"op7", "old", "mixed_chains"}
    assert set(rec["old"]["atomic"]) == {"0", "1", "2", "3", "4", "5"}
    assert set(rec["old"]["chains"]["depths"]) == {str(d) for d in DEPTHS}
    assert set(rec["mixed_chains"]["depths"]) == {str(d) for d in DEPTHS}
    json.dumps(rec, allow_nan=False)


# ---------------------------------------------------------------------------
# Verdicts and the driver summary
# ---------------------------------------------------------------------------

def test_verdict_relabel_and_a10_verdict_branches():
    assert relabel_verdict("Specialization beyond capacity") == "Specialists better"
    assert relabel_verdict("Capacity explains the A1 gain") == "Equivalent"
    assert relabel_verdict("Dense better") == "Comparator better"
    assert relabel_verdict("Inconclusive") == "Inconclusive"
    with pytest.raises(ValueError):
        relabel_verdict("Something else")
    assert a10_verdict({"mean": -0.2, "ci90": [-0.3, -0.1], "p_one_sided": 0.01}) == "Specialists better"
    assert a10_verdict({"mean": 0.02, "ci90": [-0.05, 0.09], "p_one_sided": 0.6}) == "Equivalent"
    assert a10_verdict({"mean": 0.3, "ci90": [0.2, 0.4], "p_one_sided": 0.99}) == "Comparator better"
    assert a10_verdict({"mean": -0.05, "ci90": [-0.3, 0.2], "p_one_sided": 0.3}) == "Inconclusive"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_06)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fake_record(mixed_log: float, old_log: float, chain_log: float, r2: float = 0.9) -> dict:
    def sc(v):
        return {"r2": r2, "fvu": 10.0 ** v, "log10_fvu": v}

    old = {
        "atomic": {str(k): sc(old_log) for k in range(6)},
        "atomic_mean_log10_fvu": old_log,
        "chains": {"depths": {str(d): sc(chain_log) for d in DEPTHS}, "slope": 0.0},
    }
    mixed = {"depths": {str(d): sc(mixed_log) for d in DEPTHS}, "slope": 0.0}
    return {"eval": {"op7": sc(-2.0), "old": old, "mixed_chains": mixed}, "updates": 10,
            "trainable_coordinates": 100}


def test_build_summary_contrasts_retention_and_verdicts():
    mod = _load_script("plugin_06_for_test")
    seeds = [0, 1, 2]
    spec_mixed = {0: -1.0, 1: -1.2, 2: -0.9}
    gated_mixed = {0: -0.4, 1: -0.5, 2: -0.3}
    replay_mixed = {0: -0.45, 1: -0.6, 2: -0.35}
    naive_mixed = {0: -0.8, 1: -0.8, 2: -0.7}
    records = {
        "spec_plug": {s: _fake_record(spec_mixed[s], -3.0, -2.0) for s in seeds},
        "dense_gated": {s: _fake_record(gated_mixed[s], -3.0, -2.0) for s in seeds},
        "dense_replay5": {s: _fake_record(replay_mixed[s], -2.9, -1.9) for s in seeds},
        "dense_naive": {s: _fake_record(naive_mixed[s], -2.5, -1.5) for s in seeds},
    }
    starts = {s: {"spec": _fake_record(0.0, -3.1, -2.1)["eval"]["old"],
                  "dense": _fake_record(0.0, -3.0, -2.0)["eval"]["old"]} for s in seeds}
    summary = mod.build_summary(records, starts, git_sha="test", epochs=1, tiny=True)
    assert summary["seeds"] == seeds
    assert set(summary["arms"]) == set(ARM_SPECS)
    assert set(summary["contrasts_mixed_log10_fvu"]) == {
        "spec_plug_minus_dense_replay5", "spec_plug_minus_dense_gated", "spec_plug_minus_dense_naive"
    }
    diff = summary["contrasts_mixed_log10_fvu"]["spec_plug_minus_dense_gated"]["2"]
    assert diff["n"] == 3
    assert diff["mean"] == pytest.approx(sum(spec_mixed[s] - gated_mixed[s] for s in seeds) / 3)
    assert summary["primary_verdict"]["spec_plug_minus_dense_gated"]["2"]["verdict"] == "Specialists better"
    assert set(summary["primary_verdict"]) == {"spec_plug_minus_dense_replay5", "spec_plug_minus_dense_gated"}
    retention = summary["retention_change_vs_start"]
    assert retention["spec_plug"]["start_family"] == "spec"
    assert retention["spec_plug"]["old_atomic_mean_log10_fvu"]["mean"] == pytest.approx(0.1)
    assert retention["dense_gated"]["start_family"] == "dense"
    assert retention["dense_gated"]["old_atomic_mean_log10_fvu"]["mean"] == pytest.approx(0.0)
    json.dumps(summary, allow_nan=False)


def test_build_summary_marks_verdicts_unavailable_with_one_seed():
    mod = _load_script("plugin_06_for_test_single")
    records = {"spec_plug": {0: _fake_record(-1.0, -3.0, -2.0)}, "dense_gated": {0: _fake_record(-0.4, -3.0, -2.0)}}
    summary = mod.build_summary(records, {}, git_sha="test", epochs=1, tiny=True)
    verdict = summary["primary_verdict"]["spec_plug_minus_dense_gated"]["2"]
    assert verdict["verdict"] is None and verdict["raw_verdict"] is None
