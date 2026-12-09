"""Tests for the A3 late-op addition (bhna/late_op.py and scripts/03d_late_op.py).

Uses a random-init substrate from configs/bhna_v1.yaml and synthetic masks; no checkpoints
are read from the repository. Data and epochs are tiny so the suite stays fast.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
import yaml

from bhna.chain_eval import DEPTHS
from bhna.freeze import capture_parent_state
from bhna.late_op import (
    ARM_ORDER,
    ARM_TRAINABLE,
    EWC_LAMBDAS,
    LateOpDense,
    NEW_END,
    OLD_END,
    OLD_START,
    a3_verdict,
    arm_shuffle_offset,
    evaluate,
    evaluate_atomic,
    evaluate_specialists,
    ewc_penalty,
    fisher_diag,
    old_mean_log10_fvu,
    replay_buffer,
    select_ewc_lambda,
    stage2_training_data,
    train_stage,
    val_mean_r2,
)
from bhna.specialist_training import make_atomic_stream
from bhna.specialists import Specialist
from bhna.substrate import BHNASubstrate

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "bhna_v1.yaml"
SCRIPT_03D = REPO_ROOT / "scripts" / "03d_late_op.py"
SEED = 3
TINY_N = 96
TINY_EPOCHS = 2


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


def _late(config, parent_state, masks, seed: int = SEED) -> LateOpDense:
    return LateOpDense(_substrate(config, parent_state), masks, seed)


def _all_ops_encoded(n: int, seed: int = SEED) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenated eval encodings for ops 0..5 with their op labels (n rows per op)."""
    encs, ops = [], []
    for op in range(6):
        enc, _ = make_atomic_stream(op, seed, "eval", n)
        encs.append(enc)
        ops.append(torch.full((n,), op, dtype=torch.long))
    return torch.cat(encs), torch.cat(ops)


def _stage_data(op: int = 5, n: int = TINY_N, seed: int = SEED):
    return make_atomic_stream(op, seed, "train", n)


# ---------------------------------------------------------------------------
# Routing and configuration
# ---------------------------------------------------------------------------

def test_gated_forward_routes_by_op(config, parent_state, masks):
    model = _late(config, parent_state, masks).eval()
    model.configure(trainable=(OLD_END, NEW_END), active_end=NEW_END, gated=True)
    enc, ops = _all_ops_encoded(8)
    per_row = torch.zeros(enc.shape[0], 512)
    per_row[:, :OLD_END] = 1.0
    per_row[ops == 5, :NEW_END] = 1.0
    with torch.no_grad():
        reference = model.substrate(enc, mask=per_row)
        assert torch.equal(model(enc), reference)
        # op 5 rows really differ from routing everything through 0:360
        old_only = model.substrate(enc, mask=_unit(OLD_END))
        assert not torch.equal(old_only[ops == 5], model(enc)[ops == 5])
        assert torch.equal(old_only[ops < 5], model(enc)[ops < 5])


def test_ungated_forward_uses_active_end(config, parent_state, masks):
    model = _late(config, parent_state, masks).eval()
    enc, _ = _all_ops_encoded(4)
    with torch.no_grad():
        for end in (OLD_END, NEW_END):
            model.configure(trainable=(OLD_START, NEW_END), active_end=end, gated=False)
            assert torch.equal(model(enc), model.substrate(enc, mask=_unit(end)))


def test_configure_rejects_frozen_units_and_reserves(config, parent_state, masks):
    model = _late(config, parent_state, masks)
    with pytest.raises(ValueError):
        model.configure(trainable=(100, 200), active_end=NEW_END)  # would train 0:160 units
    with pytest.raises(ValueError):
        model.configure(trainable=(200, 200), active_end=NEW_END)
    with pytest.raises(ValueError):
        model.configure(trainable=(OLD_START, NEW_END), active_end=0)
    model.substrate.alpha_V.data.fill_(0.5)
    with pytest.raises(ValueError):
        model(_all_ops_encoded(2)[0])


def test_allowed_masks_follow_configured_range(config, parent_state, masks):
    model = _late(config, parent_state, masks)
    model.configure(trainable=(360, 400), active_end=400, gated=True)
    allowed = model.allowed_masks()
    assert set(allowed) == {f"substrate.layers.{i}.{k}" for i in range(2) for k in ("W1", "b1", "W2")}
    names = dict(model.named_parameters())
    for name, m in allowed.items():
        assert m.shape == names[name].shape
        assert m.dtype == torch.bool
    assert int(allowed["substrate.layers.0.b1"].sum()) == 40
    assert bool(allowed["substrate.layers.0.b1"][360:400].all())


def test_frozen_parameters_have_no_grad(config, parent_state, masks):
    model = _late(config, parent_state, masks)
    sub = model.substrate
    assert not sub.input_stem.weight.requires_grad
    assert not sub.readout.weight.requires_grad
    assert not sub.alpha_V.requires_grad
    for layer in sub.layers:
        assert not layer.norm.weight.requires_grad
        assert layer.W1.requires_grad and layer.b1.requires_grad and layer.W2.requires_grad


def _unit(end: int) -> torch.Tensor:
    m = torch.zeros(512)
    m[:end] = 1.0
    return m


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def test_train_stage_freezes_outside_range_and_moves_inside(config, parent_state, masks):
    model = _late(config, parent_state, masks)
    model.configure(trainable=(200, 260), active_end=NEW_END, gated=False)
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    x, y = _stage_data(op=0)
    result = train_stage(model, x, y, SEED, 86_000, "cpu", epochs=TINY_EPOCHS, log=lambda s: None)
    allowed = model.allowed_masks()
    for name, p in model.named_parameters():
        b = before[name]
        if name in allowed:
            a = allowed[name]
            assert torch.equal(p.detach()[~a], b[~a]), f"frozen coordinates moved: {name}"
            assert not torch.equal(p.detach()[a], b[a]), f"trainable coordinates did not move: {name}"
        else:
            assert torch.equal(p.detach(), b), f"parameter outside the stage moved: {name}"
    assert result["updates"] == TINY_EPOCHS * math.ceil(TINY_N / 256)
    assert math.isfinite(result["final_train_loss"])


def test_naive_new_changes_old_ops_but_gated_preserves_them(config, parent_state, masks):
    x5, y5 = _stage_data(op=5, n=TINY_N)
    enc_old, _ = _all_ops_encoded(32)
    enc_old = enc_old[: 5 * 32]  # ops 0..4 only (first five blocks of 32 rows)

    naive = _late(config, parent_state, masks)
    naive.configure(trainable=(OLD_END, NEW_END), active_end=NEW_END, gated=False)
    gated = _late(config, parent_state, masks)
    gated.configure(trainable=(OLD_END, NEW_END), active_end=NEW_END, gated=True)

    with torch.no_grad():
        naive_before = naive.eval()(enc_old).clone()
        gated_before = gated.eval()(enc_old).clone()
    train_stage(naive, x5, y5, SEED, 87_100, "cpu", epochs=TINY_EPOCHS, log=lambda s: None)
    train_stage(gated, x5, y5, SEED, 87_500, "cpu", epochs=TINY_EPOCHS, log=lambda s: None)
    with torch.no_grad():
        naive_after = naive.eval()(enc_old)
        gated_after = gated.eval()(enc_old)

    op0 = slice(0, 32)
    assert not torch.equal(naive_before[op0], naive_after[op0]), "naive_new should change op 0 predictions"
    assert torch.equal(gated_before, gated_after), "gated routing must leave ops 0-4 bitwise unchanged"


def test_train_stage_rejects_bad_inputs(config, parent_state, masks):
    model = _late(config, parent_state, masks)
    x, y = _stage_data(op=0, n=8)
    with pytest.raises(ValueError):
        train_stage(model, x, y[:4], SEED, 0, "cpu", epochs=1, log=lambda s: None)
    with pytest.raises(ValueError):
        train_stage(model, x, y, -1, 0, "cpu", epochs=1, log=lambda s: None)
    with pytest.raises(ValueError):
        train_stage(model, x, y, SEED, 0, "cpu", epochs=0, log=lambda s: None)


# ---------------------------------------------------------------------------
# EWC
# ---------------------------------------------------------------------------

def test_ewc_penalty_zero_at_anchor_positive_away_with_correct_gradient(config, parent_state, masks):
    model = _late(config, parent_state, masks)
    model.configure(trainable=(OLD_START, NEW_END), active_end=NEW_END, gated=False)
    anchor = capture_parent_state(model)
    gen = torch.Generator().manual_seed(7)
    allowed = model.allowed_masks()
    fisher = {name: torch.rand(m.shape, generator=gen) * m.float() for name, m in allowed.items()}
    lam = 10.0

    with torch.no_grad():
        zero = ewc_penalty(model, lam, fisher, anchor)
    assert float(zero) == 0.0

    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in allowed:
                p.add_(0.05 * torch.randn(p.shape, generator=gen) * allowed[name].float())
    penalty = ewc_penalty(model, lam, fisher, anchor)
    assert float(penalty.detach()) > 0.0

    params = dict(model.named_parameters())
    grads = torch.autograd.grad(penalty, [params[n] for n in fisher])
    for name, g in zip(fisher, grads):
        expected = lam * fisher[name] * allowed[name].float() * (params[name].detach() - anchor[name])
        assert torch.allclose(g, expected, atol=1e-6), name
        # descent moves each coordinate toward its anchor value
        moved = params[name].detach() - 0.01 * g
        assert torch.all((moved - anchor[name]).abs() <= (params[name].detach() - anchor[name]).abs() + 1e-7)


def test_ewc_rejects_mismatched_tables(config, parent_state, masks):
    model = _late(config, parent_state, masks)
    anchor = capture_parent_state(model)
    fisher = {name: torch.ones_like(p) for name, p in model.named_parameters() if name in model.allowed_masks()}
    with pytest.raises(ValueError):
        train_stage(model, *_stage_data(op=5, n=8), SEED, 0, "cpu", epochs=1,
                    ewc=(-1.0, fisher, anchor), log=lambda s: None)
    with pytest.raises(ValueError):
        train_stage(model, *_stage_data(op=5, n=8), SEED, 0, "cpu", epochs=1,
                    ewc=(1.0, fisher, {}), log=lambda s: None)


def test_select_ewc_lambda_ties_go_to_smaller():
    assert select_ewc_lambda({10.0: 0.9, 100.0: 0.95, 1000.0: 0.94, 10000.0: 0.1}) == 100.0
    assert select_ewc_lambda({10.0: 0.9, 100.0: 0.9, 1000.0: 0.8, 10000.0: 0.8}) == 10.0
    assert tuple(EWC_LAMBDAS) == (10.0, 100.0, 1000.0, 10000.0)
    with pytest.raises(ValueError):
        select_ewc_lambda({})


# ---------------------------------------------------------------------------
# Fisher
# ---------------------------------------------------------------------------

def test_fisher_nonnegative_and_zero_outside_allowed(config, parent_state, masks):
    model = _late(config, parent_state, masks)
    model.configure(trainable=(OLD_START, OLD_END), active_end=OLD_END, gated=False)
    x, y = _stage_data(op=0, n=16)
    fisher = fisher_diag(model, x, y, batch=1)
    allowed = model.allowed_masks()
    assert set(fisher) == set(allowed)
    for name, f in fisher.items():
        assert bool((f >= 0).all()), name
        assert torch.equal(f[~allowed[name]], torch.zeros_like(f[~allowed[name]])), name
    assert any(float(f.sum()) > 0.0 for f in fisher.values())
    # units 360:400 are inactive at dense_A routing, so their Fisher is exactly zero
    assert float(fisher["substrate.layers.0.W1"][OLD_END:NEW_END].abs().sum()) == 0.0


def test_fisher_rejects_batched_per_example_request(config, parent_state, masks):
    model = _late(config, parent_state, masks)
    x, y = _stage_data(op=0, n=4)
    with pytest.raises(ValueError):
        fisher_diag(model, x, y, batch=2)


# ---------------------------------------------------------------------------
# Replay and stream selection
# ---------------------------------------------------------------------------

def test_replay_buffer_row_selection_is_exact():
    buf = replay_buffer(SEED, 600)
    xs, ys = [], []
    for op in range(5):
        x, y = make_atomic_stream(op, SEED, "train", 60_000)
        xs.append(x[:600])
        ys.append(y[:600])
    assert torch.equal(buf[0], torch.cat(xs)) and torch.equal(buf[1], torch.cat(ys))
    assert buf[0].shape == (3000, 26) and buf[1].shape == (3000, 4)


def test_stage2_data_appends_replay_after_op5_rows():
    x5, y5 = make_atomic_stream(5, SEED, "train", 60_000)
    x, y, info = stage2_training_data("replay1", SEED)
    assert info == {"op5_rows": 60_000, "replay_rows": 3000}
    assert torch.equal(x[:60_000], x5) and torch.equal(y[:60_000], y5)
    bx, by = replay_buffer(SEED, 600)
    assert torch.equal(x[60_000:], bx) and torch.equal(y[60_000:], by)
    _, _, info_naive = stage2_training_data("naive_all", SEED)
    assert info_naive == {"op5_rows": 60_000, "replay_rows": 0}


def test_stage2_shuffle_offsets_and_arm_order():
    assert ARM_ORDER == ("naive_all", "naive_new", "replay1", "replay5", "ewc", "gated")
    assert [arm_shuffle_offset(a) for a in ARM_ORDER] == [87_000, 87_100, 87_200, 87_300, 87_400, 87_500]
    assert ARM_TRAINABLE["naive_new"] == (OLD_END, NEW_END)
    assert ARM_TRAINABLE["gated"] == (OLD_END, NEW_END)
    with pytest.raises(ValueError):
        arm_shuffle_offset("dense_joint")


# ---------------------------------------------------------------------------
# Evaluation and verdicts
# ---------------------------------------------------------------------------

def test_evaluate_returns_required_keys(config, parent_state, masks):
    model = _late(config, parent_state, masks)
    model.configure(trainable=(OLD_START, NEW_END), active_end=NEW_END, gated=True)
    result = evaluate(model, SEED)
    assert set(result) == {"atomic", "old_mean_log10_fvu", "chains"}
    assert set(result["atomic"]) == set(range(6))
    assert set(result["chains"]) == set(DEPTHS)
    for depth in DEPTHS:
        assert set(result["chains"][depth]) == {"r2", "fvu", "log10_fvu"}
    assert math.isclose(result["old_mean_log10_fvu"], old_mean_log10_fvu(result["atomic"]))


def test_evaluate_atomic_covers_old_ops_only(config, parent_state, masks):
    model = _late(config, parent_state, masks)
    model.configure(trainable=(OLD_START, OLD_END), active_end=OLD_END, gated=False)
    result = evaluate_atomic(model, SEED, range(5))
    assert set(result["atomic"]) == set(range(5))
    assert "chains" not in result
    assert math.isfinite(result["old_mean_log10_fvu"])


def test_val_mean_r2_is_finite(config, parent_state, masks):
    model = _late(config, parent_state, masks)
    assert math.isfinite(val_mean_r2(model, SEED))


def test_evaluate_specialists_covers_six_ops(config, parent_state, masks):
    sub = _substrate(config, parent_state)
    specs = {op: Specialist(sub, masks, op, SEED).eval() for op in range(6)}
    result = evaluate_specialists(specs, SEED)
    assert set(result["atomic"]) == set(range(6))
    assert set(result["chains"]) == set(DEPTHS)


def test_old_mean_log10_fvu_values():
    atomic = {0: 0.9, 1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9, 5: 0.0}
    assert math.isclose(old_mean_log10_fvu(atomic), -1.0)
    floored = {op: 1.0 for op in range(6)}
    assert math.isclose(old_mean_log10_fvu(floored), -12.0)


def _paired(mean: float, ci: tuple[float, float], p_lower: float) -> dict:
    return {"mean": mean, "ci90": list(ci), "p_one_sided": p_lower}


def test_a3_verdict_four_cases():
    assert a3_verdict(_paired(-0.3, (-0.5, -0.1), 0.01)) == "Specialists better"
    assert a3_verdict(_paired(0.02, (-0.05, 0.09), 0.3)) == "Equivalent"
    assert a3_verdict(_paired(0.3, (0.1, 0.5), 0.999)) == "Replay better"
    assert a3_verdict(_paired(-0.05, (-0.2, 0.1), 0.2)) == "Inconclusive"
    with pytest.raises(ValueError):
        a3_verdict({"mean": 0.0})


# ---------------------------------------------------------------------------
# Driver (scripts/03d_late_op.py): summary logic and CLI surface
# ---------------------------------------------------------------------------

def _load_driver():
    spec = importlib.util.spec_from_file_location("late_op_cli_03d", SCRIPT_03D)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def driver():
    return _load_driver()


def test_driver_expected_update_counts(driver):
    counts = driver.expected_update_counts()
    assert counts["stage1_total"] == 40 * math.ceil(300_000 / 256)
    assert counts["stage2_op5_total"] == 40 * math.ceil(60_000 / 256)
    assert counts["replay1_total"] == 40 * math.ceil(63_000 / 256)
    assert counts["replay5_total"] == 40 * math.ceil(75_000 / 256)
    assert counts["specialists_total_6x"] == 6 * counts["stage2_op5_total"]


def test_driver_summary_verdict_and_forgetting(driver):
    seeds = [0, 1, 2, 3, 4]
    records = []
    for s in seeds:
        arms = {}
        for arm, shift in (("spec", 0.0), ("dense_joint", 0.02), ("replay5", 0.3), ("replay1", 0.25),
                           ("naive_all", 0.5), ("naive_new", 0.6), ("ewc", 0.4), ("gated", 0.1)):
            arms[arm] = _record(arm, s, shift)
        arms["dense_A"] = {"atomic": {str(op): 0.99 for op in range(5)},
                           "old_mean_log10_fvu": -2.0, "chains": None,
                           "updates": 46880, "checkpoint": {"path": "x", "sha256": "y"}}
        records.append({"seed": s, "arms": arms, "git_sha": "abc", "lambda": {"selected": 100.0, "sweep": {}}})
    summary = driver.summarize(records, sha="abc")
    verdict = summary["verdict"]
    # spec sits exactly 0.3 below replay5 on every seed (zero spread), so the A2 rule gives
    # mean <= -0.1 with p ~ 0: "Specialists better" at both primary depths.
    assert verdict["2"]["verdict"] == "Specialists better"
    assert verdict["8"]["verdict"] == "Specialists better"
    assert math.isclose(verdict["2"]["mean"], -0.3, abs_tol=1e-9)
    # forgetting: naive_all old metric minus dense_A (-2.0), mean over seeds of (0.5 + 0.001 s)
    forgetting = summary["forgetting"]["naive_all"]
    assert forgetting["n"] == 5
    assert math.isclose(forgetting["mean"], 0.502, abs_tol=1e-9)


def _record(arm: str, seed: int, shift: float) -> dict:
    # base log10 FVU depends on depth; spec is the reference (shift 0) and each arm adds ``shift``
    chains = {}
    for d in DEPTHS:
        base = -2.0 + 0.01 * d
        chains[str(d)] = {"r2": 0.9, "fvu": 0.1, "log10_fvu": base + shift + 0.001 * seed}
    atomic = {str(op): 0.99 for op in range(6)}
    old = -2.0 + shift + 0.001 * seed
    return {"atomic": atomic, "old_mean_log10_fvu": old, "chains": chains,
            "updates": 9400, "checkpoint": {"path": "x", "sha256": "y"}}


def test_driver_cli_defaults(driver):
    parser = driver.build_parser()
    args = parser.parse_args([])
    assert list(args.seeds) == [0, 1, 2, 3, 4]
    assert args.device == "auto"
    assert args.checkpoint_dir.name == "a3_late_op"
    assert args.out.name == "a3_late_op"
    assert args.queue.name == "queue"
    assert SCRIPT_03D.exists()
