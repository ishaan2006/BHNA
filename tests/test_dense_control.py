"""Tests for the A2 dense fine-tune control (bhna/dense_control.py and scripts/03c_dense_control.py).

Uses a random-init substrate from configs/bhna_v1.yaml and synthetic masks; no checkpoints
are read from the repository.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import yaml

import bhna.io as bio
from bhna.chain_eval import DEPTHS
from bhna.dense_control import (
    A5_OP_WEIGHTS,
    DenseControl,
    a2_verdict,
    mean_val_fvu,
    select_epoch,
    steps_per_epoch,
    train_dense,
)
from bhna.io import sha256_file
from bhna.specialist_training import CHECKPOINT_EPOCHS
from bhna.specialists import Specialist, private_slice
from bhna.substrate import BHNASubstrate

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "bhna_v1.yaml"
SCRIPT_03C = REPO_ROOT / "scripts" / "03c_dense_control.py"
SCRIPT_03B = REPO_ROOT / "scripts" / "03b_eval_chains.py"
SEED = 3
TINY = {"epochs": 3, "n_train": 64, "n_eval": 32, "checkpoints": (1, 3)}
REQUIRED_METRIC_KEYS = {
    "val_atomic_r2", "eval_atomic_r2", "mean_val_atomic_r2", "train_loss", "lr", "updates", "freeze_check",
}
REQUIRED_STATE_KEYS = {"model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "epoch"}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def config() -> dict:
    with open(CONFIG_PATH) as handle:
        return yaml.safe_load(handle)


@pytest.fixture(scope="module")
def parent_state(config) -> dict:
    """Clone of a random-init parent state dict; every substrate below loads these weights."""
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


def _dense(config, parent_state, masks, seed: int = SEED) -> DenseControl:
    return DenseControl(_substrate(config, parent_state), masks, seed)


def _encoded(n: int = 32, seed: int = 11) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, 26, generator=gen)


# ---------------------------------------------------------------------------
# Initialization and structure
# ---------------------------------------------------------------------------

def test_init_matches_six_independent_specialist_slices(config, parent_state, masks):
    dense = _dense(config, parent_state, masks)
    for op in range(6):
        ps, pe = private_slice(op)
        spec = Specialist(_substrate(config, parent_state), masks, op, SEED)
        for dl, sl in zip(dense.substrate.layers, spec.substrate.layers):
            assert torch.equal(dl.W1[ps:pe], sl.W1[ps:pe]), f"op {op} W1"
            assert torch.equal(dl.b1[ps:pe], sl.b1[ps:pe]), f"op {op} b1"
            assert torch.equal(dl.W2[:, ps:pe], sl.W2[:, ps:pe]), f"op {op} W2"


def test_init_keeps_parent_outside_dense_slice_and_changes_inside(config, parent_state, masks):
    dense = _dense(config, parent_state, masks)
    sd = dense.substrate.state_dict()
    for name, before in parent_state.items():
        if name.startswith("layers."):
            continue
        assert torch.equal(sd[name], before), f"non-layer parameter changed at init: {name}"
    for idx in range(2):
        for key in ("W1", "b1"):
            name = f"layers.{idx}.{key}"
            before = parent_state[name]
            after = sd[name]
            assert torch.equal(after[:160], before[:160]), f"{name} general rows changed"
            assert torch.equal(after[400:], before[400:]), f"{name} reserve rows changed"
    # The parent b1 is all zeros (zero init), so b1 may legitimately match it at init; W1 must change.
    for idx in range(2):
        name = f"layers.{idx}.W1"
        assert not torch.equal(sd[name][160:400], parent_state[name][160:400]), f"{name} dense rows unchanged"
        assert torch.equal(parent_state[f"layers.{idx}.b1"], torch.zeros(512))
        name = f"layers.{idx}.W2"
        assert torch.equal(sd[name][:, :160], parent_state[name][:, :160])
        assert torch.equal(sd[name][:, 400:], parent_state[name][:, 400:])
        assert not torch.equal(sd[name][:, 160:400], parent_state[name][:, 160:400])


def test_active_mask_and_allowed_masks(config, parent_state, masks):
    dense = _dense(config, parent_state, masks)
    active = dense.active_mask
    assert active.dtype == torch.float32 and tuple(active.shape) == (512,)
    assert int(active.sum().item()) == 400
    assert torch.equal(active[:400], torch.ones(400))
    assert torch.equal(active[400:], torch.zeros(112))

    allowed = dense.allowed_masks()
    expected_keys = {f"substrate.layers.{i}.{p}" for i in range(2) for p in ("W1", "b1", "W2")}
    assert set(allowed) == expected_keys
    assert expected_keys <= {name for name, _ in dense.named_parameters()}
    for i in range(2):
        w1 = allowed[f"substrate.layers.{i}.W1"]
        b1 = allowed[f"substrate.layers.{i}.b1"]
        w2 = allowed[f"substrate.layers.{i}.W2"]
        assert w1.shape == (512, 64) and w1.dtype == torch.bool
        assert torch.equal(w1.any(dim=1), torch.arange(512).ge(160) & torch.arange(512).lt(400))
        assert torch.equal(b1, torch.arange(512).ge(160) & torch.arange(512).lt(400))
        assert w2.shape == (64, 512)
        assert torch.equal(w2.any(dim=0), torch.arange(512).ge(160) & torch.arange(512).lt(400))


def test_trainable_coordinate_count_matches_six_specialists(config, parent_state, masks):
    dense = _dense(config, parent_state, masks)
    dense_count = sum(int(m.sum().item()) for m in dense.allowed_masks().values())
    specialist_count = 0
    for op in range(6):
        spec = Specialist(_substrate(config, parent_state), masks, op, SEED)
        specialist_count += sum(int(m.sum().item()) for m in spec.allowed_masks().values())
    assert dense_count == specialist_count == 61920


def test_freeze_flags(config, parent_state, masks):
    dense = _dense(config, parent_state, masks)
    sub = dense.substrate
    for module in (sub.input_stem, sub.readout, sub.V_FFN, sub.H_FFN):
        assert all(not p.requires_grad for p in module.parameters())
    assert not sub.alpha_V.requires_grad and not sub.alpha_H.requires_grad
    for layer in sub.layers:
        assert all(not p.requires_grad for p in layer.norm.parameters())
        assert layer.W1.requires_grad and layer.b1.requires_grad and layer.W2.requires_grad
    trainable = sub.layers[0].trainable_mask
    assert torch.equal(trainable, (torch.arange(512) >= 160).logical_and(torch.arange(512) < 400).float())


def test_active_counts_use_400_units(config, parent_state, masks):
    dense = _dense(config, parent_state, masks)
    active_params, total_params, active_flops = dense.active_counts()
    spec_active, _, spec_flops = Specialist(_substrate(config, parent_state), masks, 0, SEED).active_counts()
    assert active_params > spec_active
    assert active_flops > spec_flops
    assert total_params == sum(p.numel() for p in dense.substrate.parameters())


def test_forward_equals_substrate_with_active_mask(config, parent_state, masks):
    dense = _dense(config, parent_state, masks).eval()
    enc = _encoded(32)
    with torch.no_grad():
        ours = dense(enc)
        reference = dense.substrate(enc, mask=dense.active_mask)
    assert torch.equal(ours, reference)


def test_rejects_non_substrate_and_bad_seed(config, parent_state, masks):
    with pytest.raises(ValueError):
        DenseControl(object(), masks, SEED)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DenseControl(_substrate(config, parent_state), masks, -1)


# ---------------------------------------------------------------------------
# Training: freeze, hooks and checkpoint contract
# ---------------------------------------------------------------------------

def test_frozen_coordinates_unchanged_and_dense_slice_changes(config, parent_state, masks):
    dense = _dense(config, parent_state, masks)
    before = {k: v.detach().clone() for k, v in dense.state_dict().items()}
    allowed = dense.allowed_masks()
    hook_counts = {name: len(p._backward_hooks or {}) for name, p in dense.named_parameters()}
    results = train_dense(
        dense, SEED, "cpu", lambda *a: None, log=lambda _m: None,
        _test_config={"epochs": 1, "n_train": 64, "n_eval": 32, "checkpoints": (1,)},
    )
    assert len(results) == 1
    after = dense.state_dict()
    sub_params = dict(dense.named_parameters())
    for name, p in sub_params.items():
        if name in allowed:
            mask = allowed[name]
            assert torch.equal(p.detach()[~mask], before[name][~mask]), f"frozen coords moved: {name}"
            assert not torch.equal(p.detach()[mask], before[name][mask]), f"dense coords did not move: {name}"
        else:
            assert torch.equal(after[name], before[name]), f"non-trainable parameter moved: {name}"
    # Layer constructors register permanent hooks; train_dense's hooks must be removed in finally.
    for name, p in sub_params.items():
        assert len(p._backward_hooks or {}) == hook_counts[name], f"hooks leaked on {name}"


def test_train_dense_reports_required_metrics_and_updates(config, parent_state, masks):
    dense = _dense(config, parent_state, masks)
    calls = []

    def on_checkpoint(epoch, metrics, state):
        calls.append((epoch, metrics, state))

    results = train_dense(dense, SEED, "cpu", on_checkpoint, log=lambda _m: None, _test_config=TINY)
    assert [c[0] for c in calls] == [1, 3]
    assert [r["epoch"] for r in results] == [1, 3]
    per_epoch_steps = steps_per_epoch(6 * 64)  # 6 ops x 64 rows = 384 rows -> 2 steps
    assert per_epoch_steps == 2
    for epoch, metrics, state in calls:
        assert REQUIRED_METRIC_KEYS <= set(metrics)
        assert len(metrics["val_atomic_r2"]) == 6 and len(metrics["eval_atomic_r2"]) == 6
        assert all(isinstance(v, float) and math.isfinite(v) for v in metrics["val_atomic_r2"])
        assert metrics["updates"] == epoch * per_epoch_steps
        assert metrics["freeze_check"] == {"first_update": True, "checkpoint": True}
        assert REQUIRED_STATE_KEYS <= set(state)
        assert state["epoch"] == epoch
        assert metrics["mean_val_atomic_r2"] == pytest.approx(sum(metrics["val_atomic_r2"]) / 6)


def test_checkpoint_state_is_deep_copied(config, parent_state, masks):
    dense = _dense(config, parent_state, masks)
    captured = {}

    def on_checkpoint(epoch, metrics, state):
        captured.setdefault(epoch, copy.deepcopy(state))

    train_dense(dense, SEED, "cpu", on_checkpoint, log=lambda _m: None, _test_config=TINY)
    first = captured[1]
    later = {k: v.detach().clone() for k, v in dense.state_dict().items()}
    # Training continued after epoch 1; the stored epoch-1 state must differ from the final model.
    assert any(not torch.equal(first["model_state_dict"][k], later[k]) for k in later)


def test_resume_matches_straight_run_bitwise(config, parent_state, masks):
    cfg = {"epochs": 3, "n_train": 64, "n_eval": 32, "checkpoints": (1, 2, 3)}
    straight_states = {}

    def record_straight(epoch, metrics, state):
        straight_states[epoch] = state

    straight = _dense(config, parent_state, masks)
    train_dense(straight, SEED, "cpu", record_straight, log=lambda _m: None, _test_config=cfg)

    resumed = _dense(config, parent_state, masks)
    resumed_states = {}

    def record_resumed(epoch, metrics, state):
        resumed_states[epoch] = state

    train_dense(
        resumed, SEED, "cpu", record_resumed, resume=straight_states[1],
        log=lambda _m: None, _test_config=cfg,
    )
    assert sorted(resumed_states) == [2, 3]
    for epoch in (2, 3):
        a, b = straight_states[epoch], resumed_states[epoch]
        assert a["epoch"] == b["epoch"] == epoch
        for key in a["model_state_dict"]:
            assert torch.equal(a["model_state_dict"][key], b["model_state_dict"][key]), f"ep{epoch} {key}"
        assert a["optimizer_state_dict"]["param_groups"] == b["optimizer_state_dict"]["param_groups"]
        for idx, st in a["optimizer_state_dict"]["state"].items():
            for k, v in st.items():
                assert torch.equal(v, b["optimizer_state_dict"]["state"][idx][k]), f"opt ep{epoch} {k}"
        assert a["scheduler_state_dict"] == b["scheduler_state_dict"]


def test_resume_epoch_out_of_range_raises(config, parent_state, masks):
    donor_states = {}
    train_dense(_dense(config, parent_state, masks), SEED, "cpu",
                lambda e, m, st: donor_states.setdefault(e, st), log=lambda _m: None, _test_config=TINY)
    bad = dict(donor_states[1])
    bad["epoch"] = 9  # epochs == 3 in TINY
    with pytest.raises(ValueError, match="outside"):
        train_dense(_dense(config, parent_state, masks), SEED, "cpu", lambda *a: None,
                    resume=bad, log=lambda _m: None, _test_config=TINY)


def test_unknown_test_config_key_rejected(config, parent_state, masks):
    dense = _dense(config, parent_state, masks)
    with pytest.raises(ValueError):
        train_dense(dense, SEED, "cpu", lambda *a: None, log=lambda _m: None,
                    _test_config={"epochs": 1, "bogus": 2})


# ---------------------------------------------------------------------------
# Selection rule (validation only)
# ---------------------------------------------------------------------------

def _rec(epoch: int, vals: list[float]) -> dict:
    return {"epoch": epoch, "val_atomic_r2": vals}


def test_select_epoch_picks_best_mean_among_eligible():
    records = [
        _rec(5, [0.99] * 6),           # eligible, mean 0.99
        _rec(10, [0.995] * 6),         # eligible, mean 0.995 (best)
        _rec(15, [0.999, 0.999, 0.999, 0.999, 0.999, 0.97]),  # not eligible despite high mean
        _rec(25, [0.995] * 6),         # eligible, tie with 10
        _rec(40, [0.9] * 6),
    ]
    sel = select_epoch(records)
    assert sel["epoch"] == 10
    assert sel["flag"] is None
    assert sel["all_six_val_ge_0.98"] is True
    assert sel["eligible_epochs"] == [5, 10, 25]


def test_select_epoch_ties_go_to_earlier_epoch():
    records = [_rec(25, [0.99] * 6), _rec(10, [0.99] * 6), _rec(40, [0.98] * 6)]
    assert select_epoch(records)["epoch"] == 10


def test_select_epoch_ineligible_takes_best_mean_and_flags():
    records = [
        _rec(5, [0.95, 0.97, 0.9, 0.9, 0.9, 0.9]),
        _rec(10, [0.96, 0.96, 0.96, 0.96, 0.96, 0.96]),
        _rec(15, [0.94] * 6),
    ]
    sel = select_epoch(records)
    assert sel["epoch"] == 10
    assert sel["flag"] == "no_epoch_all_six_ge_0.98"
    assert sel["all_six_val_ge_0.98"] is False
    assert sel["eligible_epochs"] == []


def test_select_epoch_ineligible_tie_goes_earlier():
    records = [_rec(40, [0.9] * 6), _rec(5, [0.9] * 6)]
    sel = select_epoch(records)
    assert sel["epoch"] == 5 and sel["flag"] == "no_epoch_all_six_ge_0.98"


def test_select_epoch_rejects_bad_input():
    with pytest.raises(ValueError):
        select_epoch([])
    with pytest.raises(ValueError):
        select_epoch([_rec(5, [0.99] * 5)])


# ---------------------------------------------------------------------------
# A2 verdict on synthetic paired data
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def paired_stats():
    return _load_module("eval_chains_03b_for_a2_tests", SCRIPT_03B).paired_stats


def test_verdict_specialization_beyond_capacity(paired_stats):
    stats = paired_stats([-0.30, -0.32, -0.28, -0.31, -0.29])
    assert stats["mean"] <= -0.1 and stats["p_one_sided"] < 0.05
    assert a2_verdict(stats) == "Specialization beyond capacity"


def test_verdict_capacity_explains_gain(paired_stats):
    stats = paired_stats([0.01, -0.02, 0.03, -0.01, 0.0])
    lo, hi = stats["ci90"]
    assert -0.1 <= lo and hi <= 0.1
    assert a2_verdict(stats) == "Capacity explains the A1 gain"


def test_verdict_dense_better(paired_stats):
    stats = paired_stats([0.50, 0.45, 0.55, 0.60, 0.50])
    assert stats["mean"] >= 0.1 and 1.0 - stats["p_one_sided"] < 0.05
    assert a2_verdict(stats) == "Dense better"


def test_verdict_inconclusive(paired_stats):
    wide = paired_stats([-0.5, 0.4, -0.3, 0.6, -0.2])
    assert a2_verdict(wide) == "Inconclusive"
    # Mean beyond -0.1 but not significant: not 'Specialization beyond capacity'.
    noisy = paired_stats([-0.5, 0.3, -0.6, 0.2, -0.1])
    assert noisy["mean"] <= -0.1 and noisy["p_one_sided"] >= 0.05
    assert a2_verdict(noisy) == "Inconclusive"


def test_verdict_requires_stats():
    with pytest.raises(ValueError):
        a2_verdict({"mean": None, "ci90": None, "p_one_sided": None})


def test_verdict_outcomes_cover_all_four_labels(paired_stats):
    """Across synthetic shifts plus one noisy dataset, all four labels occur and each is exact."""
    labels = set()
    base = [0.02, -0.03, 0.01, -0.02, 0.0]
    datasets = [[shift + b for b in base] for shift in (-0.5, -0.2, -0.05, 0.0, 0.05, 0.2, 0.5)]
    datasets.append([-0.5, 0.4, -0.3, 0.6, -0.2])
    for diffs in datasets:
        labels.add(a2_verdict(paired_stats(diffs)))
    assert labels == {
        "Specialization beyond capacity",
        "Capacity explains the A1 gain",
        "Dense better",
        "Inconclusive",
    }


# ---------------------------------------------------------------------------
# Driver (scripts/03c_dense_control.py): summary and end-to-end seed run
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cli():
    return _load_module("dense_control_cli_03c", SCRIPT_03C)


def _a1_seed(seed: int, spec_shift: float, p1_shift: float) -> dict:
    spec = {str(d): {"log10_fvu": -2.0 + 0.01 * d + spec_shift + 0.001 * seed} for d in DEPTHS}
    p1 = {str(d): {"log10_fvu": -2.0 + 0.01 * d + p1_shift} for d in DEPTHS}
    return {
        "seed": seed,
        "arms": {
            "specialist_chain": {"depths": spec, "slope": 0.1},
            "phase1_chain": {"depths": p1, "slope": 0.2},
        },
    }


def test_expected_update_counts(cli):
    counts = cli.expected_update_counts()
    assert counts["dense_per_epoch"] == 1407
    assert counts["dense_total"] == 56280
    assert counts["specialists_total_6x"] == 6 * 40 * math.ceil(60000 / 256) == 56400


def test_summarize_produces_contrasts_and_verdicts(cli):
    seeds = [0, 1, 2, 3, 4]
    dense_by_seed = []
    a1 = {}
    for s in seeds:
        depths = {str(d): {"log10_fvu": -2.5 + 0.01 * d + 0.001 * s} for d in DEPTHS}
        # specialist - dense at depth 2 is about -0.3 (specialization beyond capacity);
        # at depth 8 about +0.5 (dense better).
        a1[s] = _a1_seed(s, spec_shift=0.0, p1_shift=0.0)
        for d in DEPTHS:
            if d == 2:
                a1[s]["arms"]["specialist_chain"]["depths"]["2"]["log10_fvu"] = depths["2"]["log10_fvu"] - 0.3 + 0.001 * s
            if d == 8:
                a1[s]["arms"]["specialist_chain"]["depths"]["8"]["log10_fvu"] = depths["8"]["log10_fvu"] + 0.5 + 0.001 * s
        dense_by_seed.append({"seed": s, "selected_epoch": 40, "flag": None, "updates_total": 56280,
                              "depths": depths, "slope": 0.3})
    summary = cli.summarize(dense_by_seed, a1, sha="abc1234")
    assert summary["git_sha"] == "abc1234"
    assert summary["updates"]["dense_total_per_seed"] == {str(s): 56280 for s in seeds}
    assert summary["updates"]["specialists_expected_total_6x"] == 56400
    assert summary["verdict"]["2"]["verdict"] == "Specialization beyond capacity"
    assert summary["verdict"]["8"]["verdict"] == "Dense better"
    assert set(summary["paired"]["specialist_chain_minus_dense_chain"]) == {str(d) for d in DEPTHS} | {"slope"}
    assert set(summary["paired"]["dense_chain_minus_phase1_chain"]) == {str(d) for d in DEPTHS} | {"slope"}
    assert summary["paired"]["dense_chain_minus_phase1_chain"]["slope"]["n"] == 5


def test_check_a1_summary_detects_mismatch(cli):
    a1 = {s: _a1_seed(s, 0.0, 0.0) for s in (0, 1)}

    def arm_summary(arm):
        out = {"seeds": [0, 1], "depths": {}}
        for d in DEPTHS:
            vals = [a1[s]["arms"][arm]["depths"][str(d)]["log10_fvu"] for s in (0, 1)]
            out["depths"][str(d)] = {"log10_fvu": {"per_seed": vals}}
        return out

    good = {"arms": {"specialist_chain": arm_summary("specialist_chain"),
                     "phase1_chain": arm_summary("phase1_chain")}}
    cli.check_a1_summary(good, a1)
    bad = copy.deepcopy(good)
    bad["arms"]["phase1_chain"]["depths"]["8"]["log10_fvu"]["per_seed"][1] += 1e-3
    with pytest.raises(ValueError):
        cli.check_a1_summary(bad, a1)


def _write_fake_inputs(tmp_path: Path, config: dict, parent_state: dict, masks: dict, seed: int) -> dict:
    """Create a legacy-shaped parent and an E1 selection for ``seed`` under tmp_path."""
    parent_dir = tmp_path / "parents"
    parent_dir.mkdir()
    parent_path = parent_dir / f"phase1_general_seed{seed}.pt"
    torch.save({"config": config, "model_state_dict": parent_state}, parent_path)
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    mask_path = mask_dir / f"mask_seed{seed}.pt"
    torch.save(masks, mask_path)
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"selected_masks_by_seed": [
        {"seed": seed, "mask_path": str(mask_path), "mask_sha256": sha256_file(mask_path)}]}))
    return {"parent_dir": parent_dir, "parent_sha": sha256_file(parent_path),
            "selection": selection}


def test_run_seed_end_to_end_with_resume(tmp_path, monkeypatch, config, parent_state, masks, cli):
    """Full driver path on a tiny config: train to ep40, select, evaluate, then resume after deletion."""
    from bhna.admission import AdmissionQueue

    seed = 0
    fixture = _write_fake_inputs(tmp_path, config, parent_state, masks, seed)
    monkeypatch.setitem(bio.LEGACY_PHASE1_SHA256, seed, fixture["parent_sha"])

    tiny_full = {"epochs": 40, "n_train": 64, "n_eval": 32, "checkpoints": CHECKPOINT_EPOCHS}
    real_train = cli.train_dense

    def tiny_train(model, seed_, device, on_checkpoint, resume=None, *, log=print):
        return real_train(model, seed_, device, on_checkpoint, resume=resume, log=lambda _m: None,
                          _test_config=tiny_full)

    monkeypatch.setattr(cli, "train_dense", tiny_train)
    ckpt_dir = tmp_path / "ckpt"
    out = tmp_path / "out"
    queue = AdmissionQueue(tmp_path / "queue", max_jobs=1, threads_per_job=1)

    result = cli.run_seed(
        seed, checkpoint_dir=ckpt_dir, out=out, parent_dir=fixture["parent_dir"],
        e1_selection=fixture["selection"], device="cpu", queue=queue, sha="testsha",
        log=lambda _m: None,
    )
    seed_dir = ckpt_dir / f"seed{seed}"
    assert sorted(p.name for p in seed_dir.iterdir()) == sorted(f"ep{e}.pt" for e in CHECKPOINT_EPOCHS)
    for e in CHECKPOINT_EPOCHS:
        assert (out / f"seed{seed}_ep{e}.json").is_file()
    assert result["updates_total"] == 40 * 2  # 384 rows -> 2 steps per epoch
    assert result["selected_epoch"] in CHECKPOINT_EPOCHS
    assert result["flag"] in (None, "no_epoch_all_six_ge_0.98")
    assert result["checkpoint"]["sha256"] == sha256_file(result["checkpoint"]["path"])
    assert set(result["depths"]) == {str(d) for d in DEPTHS}
    assert (out / f"seed{seed}.json").is_file()

    # Keep the epoch-40 model, delete the last two checkpoints and records, and resume.
    final_before = torch.load(seed_dir / "ep40.pt", weights_only=False)["model_state_dict"]
    for e in (25, 40):
        (seed_dir / f"ep{e}.pt").unlink()
        (out / f"seed{seed}_ep{e}.json").unlink()

    result_again = cli.run_seed(
        seed, checkpoint_dir=ckpt_dir, out=out, parent_dir=fixture["parent_dir"],
        e1_selection=fixture["selection"], device="cpu", queue=queue, sha="testsha",
        log=lambda _m: None,
    )
    final_after = torch.load(seed_dir / "ep40.pt", weights_only=False)["model_state_dict"]
    for key in final_before:
        assert torch.equal(final_before[key], final_after[key]), f"resume changed {key}"
    assert result_again["selected_epoch"] == result["selected_epoch"]
    assert result_again["depths"] == result["depths"]
    assert (out / f"seed{seed}_ep40.json").is_file()
    statuses = [json.loads(p.read_text())["status"] for p in queue.jobs.glob("*/status.json")]
    assert statuses and set(statuses) == {"succeeded"}


# ---------------------------------------------------------------------------
# Amendment A5: op_weights and mean_val_fvu
# ---------------------------------------------------------------------------

def test_op_weights_none_reproduces_previous_training(config, parent_state, masks):
    d_default = _dense(config, parent_state, masks)
    d_none = _dense(config, parent_state, masks)
    rec_default = train_dense(d_default, SEED, "cpu", lambda _e, _m, _s: None, log=lambda _m: None, _test_config=TINY)
    rec_none = train_dense(
        d_none, SEED, "cpu", lambda _e, _m, _s: None, op_weights=None, log=lambda _m: None, _test_config=TINY
    )
    assert rec_default == rec_none
    assert "op_weights" not in rec_none[-1]
    for k, v in d_default.substrate.state_dict().items():
        assert torch.equal(v, d_none.substrate.state_dict()[k]), f"mismatch in {k}"


def test_op_weights_unit_matches_unweighted_loss(config, parent_state, masks):
    d_none = _dense(config, parent_state, masks)
    d_ones = _dense(config, parent_state, masks)
    rec_none = train_dense(d_none, SEED, "cpu", lambda _e, _m, _s: None, log=lambda _m: None, _test_config=TINY)
    rec_ones = train_dense(
        d_ones, SEED, "cpu", lambda _e, _m, _s: None, op_weights=(1.0,) * 6, log=lambda _m: None, _test_config=TINY
    )
    assert rec_ones[-1]["train_loss"] == pytest.approx(rec_none[-1]["train_loss"], abs=1e-6)
    assert rec_ones[-1]["op_weights"] == [1.0] * 6


def test_op_weights_non_unit_changes_results_and_records_weights(config, parent_state, masks):
    d_none = _dense(config, parent_state, masks)
    d_a5 = _dense(config, parent_state, masks)
    train_dense(d_none, SEED, "cpu", lambda _e, _m, _s: None, log=lambda _m: None, _test_config=TINY)
    rec_a5 = train_dense(
        d_a5, SEED, "cpu", lambda _e, _m, _s: None, op_weights=A5_OP_WEIGHTS, log=lambda _m: None, _test_config=TINY
    )
    assert rec_a5[-1]["op_weights"] == list(A5_OP_WEIGHTS)
    assert not torch.equal(d_none.substrate.layers[0].W1, d_a5.substrate.layers[0].W1)


def test_op_weights_invalid_length_raises(config, parent_state, masks):
    d = _dense(config, parent_state, masks)
    with pytest.raises(ValueError, match="length 6"):
        train_dense(d, SEED, "cpu", lambda _e, _m, _s: None, op_weights=(1.0, 2.0), log=lambda _m: None, _test_config=TINY)


def test_mean_val_fvu():
    rec = {"val_atomic_r2": [0.9, 0.8, 1.0, 0.7, 0.6, 0.8]}
    assert mean_val_fvu(rec) == pytest.approx((0.1 + 0.2 + 0.0 + 0.3 + 0.4 + 0.2) / 6.0)
    with pytest.raises(ValueError, match="6 entries"):
        mean_val_fvu({"val_atomic_r2": [0.9, 0.8]})


def test_cli_op_weights_a5_threads_weights_and_experiment_id(tmp_path, monkeypatch, config, parent_state, masks, cli):
    from bhna.admission import AdmissionQueue

    seed = 0
    fixture = _write_fake_inputs(tmp_path, config, parent_state, masks, seed)
    monkeypatch.setitem(bio.LEGACY_PHASE1_SHA256, seed, fixture["parent_sha"])

    seen_op_weights = []
    tiny_full = {"epochs": 40, "n_train": 64, "n_eval": 32, "checkpoints": CHECKPOINT_EPOCHS}
    real_train = cli.train_dense

    def fake_train(model, seed_, device, on_checkpoint, resume=None, *, op_weights=None, log=print):
        seen_op_weights.append(op_weights)
        return real_train(
            model, seed_, device, on_checkpoint, resume=resume, op_weights=op_weights,
            log=lambda _m: None, _test_config=tiny_full,
        )

    monkeypatch.setattr(cli, "train_dense", fake_train)
    ckpt_dir = tmp_path / "ckpt_a5"
    out = tmp_path / "out_a5"
    queue = AdmissionQueue(tmp_path / "queue_a5", max_jobs=1, threads_per_job=1)

    result = cli.run_seed(
        seed, checkpoint_dir=ckpt_dir, out=out, parent_dir=fixture["parent_dir"],
        e1_selection=fixture["selection"], device="cpu", queue=queue, sha="testsha",
        op_weights=A5_OP_WEIGHTS, experiment_id=cli.A5_EXPERIMENT_ID, log=lambda _m: None,
    )
    assert seen_op_weights == [A5_OP_WEIGHTS]
    assert result["experiment_id"] == "bhna_v1_a5_dense_reweighted"
    assert result["op_weights"] == list(A5_OP_WEIGHTS)
    ep_rec = json.loads((out / f"seed{seed}_ep40.json").read_text())
    assert ep_rec["experiment_id"] == "bhna_v1_a5_dense_reweighted"
    assert ep_rec["op_weights"] == list(A5_OP_WEIGHTS)
    ckpt = torch.load(ckpt_dir / f"seed{seed}" / "ep40.pt", weights_only=False)
    assert ckpt["metrics"]["op_weights"] == list(A5_OP_WEIGHTS)


def test_summarize_without_a1():
    mod = _load_module("dense_control_03c_no_a1", Path(__file__).resolve().parents[1] / "scripts" / "03c_dense_control.py")
    seed_results = [
        {
            "seed": s,
            "selected_epoch": 5,
            "flag": None,
            "updates_total": 100,
            "slope": 0.1 + 0.01 * s,
            "depths": {str(d): {"log10_fvu": -3.0 + 0.05 * d} for d in mod.DEPTHS},
        }
        for s in (5, 6)
    ]
    summary = mod.summarize(seed_results, None, sha="deadbeef")
    assert summary["seeds"] == [5, 6]
    assert set(summary["descriptive"]) == {mod.ARM_DENSE}
    assert summary["paired"] == {}
    assert summary["verdict"] == {}
