"""Tests for Amendment A1 chain evaluation (bhna/chain_eval.py and scripts/03b_eval_chains.py).

Substrates are random-init from configs/bhna_v1.yaml; no real checkpoints are used.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from bhna.chain_eval import (
    DEPTHS,
    ChainSet,
    chain_predict,
    generator_spec,
    make_chain_sets,
    phase1_direct_predict,
    phase1_step,
    score,
    slope,
    specialist_step,
)
from bhna.data import NONE_OP, apply_op, compute_r2, encode_sample, get_cyclic_splits
from bhna.io import save_checkpoint, sha256_file
from bhna.specialists import Specialist
from bhna.substrate import BHNASubstrate

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "bhna_v1.yaml"
SCRIPT = REPO_ROOT / "scripts" / "03b_eval_chains.py"


@pytest.fixture(scope="module")
def config() -> dict:
    with open(CONFIG_PATH) as handle:
        return yaml.safe_load(handle)


@pytest.fixture(scope="module")
def chain_sets() -> dict[int, ChainSet]:
    return make_chain_sets(0)


def _substrate(config: dict, seed: int = 0) -> BHNASubstrate:
    torch.manual_seed(seed)
    return BHNASubstrate(config).float().eval()


def _apply_grouped(prev: torch.Tensor, op: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Independent oracle: apply_op per op-group (distinct from the library's internal helper)."""
    out = prev.clone()
    for value in range(6):
        mask = op == value
        if mask.any():
            out[mask] = apply_op(value, prev[mask], p[mask])
    return out


def _onehot_block(ops: torch.Tensor) -> torch.Tensor:
    return F.one_hot(ops, num_classes=7).to(torch.float32)


# ---------------------------------------------------------------------------
# Chain sets
# ---------------------------------------------------------------------------

def test_make_chain_sets_is_deterministic(chain_sets):
    again = make_chain_sets(0)
    assert list(again) == list(DEPTHS)
    for depth in DEPTHS:
        a, b = chain_sets[depth], again[depth]
        assert a.depth == depth == b.depth
        for name in ("x", "ops", "params", "y"):
            assert torch.equal(getattr(a, name), getattr(b, name)), (depth, name)


def test_different_seeds_produce_different_chains(chain_sets):
    other = make_chain_sets(1)
    for depth in DEPTHS:
        assert not torch.equal(chain_sets[depth].x, other[depth].x)


def test_sizes_and_shapes(chain_sets):
    for depth in DEPTHS:
        cs = chain_sets[depth]
        expected_n = 6000 if depth == 2 else 2000
        assert cs.n == expected_n
        assert cs.x.shape == (expected_n, 4)
        assert cs.ops.shape == (expected_n, depth)
        assert cs.ops.dtype == torch.long
        assert cs.params.shape == (expected_n, depth, 4)
        assert cs.y.shape == (expected_n, 4)
        assert cs.x.dtype == torch.float32 and cs.params.dtype == torch.float32


def test_depth2_pairs_are_the_24_heldout_pairs_pair_major(chain_sets):
    _, heldout = get_cyclic_splits((1,))
    assert len(heldout) == 24
    cs = chain_sets[2]
    blocks = cs.ops.reshape(24, 250, 2)
    for i, pair in enumerate(heldout):
        block = blocks[i]
        assert torch.equal(block, torch.tensor(pair, dtype=torch.long).expand(250, 2)), i


def test_chain_ops_no_consecutive_equal_and_in_range(chain_sets):
    for depth in (3, 4, 6, 8):
        ops = chain_sets[depth].ops
        assert int(ops.min()) >= 0 and int(ops.max()) <= 5
        assert bool((ops[:, 1:] != ops[:, :-1]).all()), depth
        freq = torch.bincount(ops.reshape(-1), minlength=6).double() / ops.numel()
        assert torch.all((freq - 1 / 6).abs() < 0.02), (depth, freq.tolist())


def test_y_matches_scalar_apply_op_reference(chain_sets):
    for depth in DEPTHS:
        cs = chain_sets[depth]
        for row in range(5):
            y_ref = cs.x[row].clone()
            for k in range(depth):
                y_ref = apply_op(int(cs.ops[row, k]), y_ref, cs.params[row, k])
            assert torch.allclose(cs.y[row], y_ref, atol=1e-6), (depth, row)


def test_params_respect_min_norm(chain_sets):
    for depth in DEPTHS:
        norms = chain_sets[depth].params.norm(dim=-1)
        assert bool((norms >= 0.25 * 0.999).all()), depth


# ---------------------------------------------------------------------------
# Scoring and oracle
# ---------------------------------------------------------------------------

def test_oracle_step_gives_r2_one_at_every_depth(chain_sets):
    def oracle(prev, op, p):
        return _apply_grouped(prev, op, p)

    for depth in DEPTHS:
        cs = chain_sets[depth]
        pred = chain_predict(oracle, cs)
        result = score(cs.y, pred)
        assert result["r2"] == 1.0, depth
        assert result["fvu"] == pytest.approx(1e-12)
        assert result["log10_fvu"] == pytest.approx(-12.0)


def test_score_floors_fvu_when_prediction_is_exact():
    y = torch.randn(50, 4)
    result = score(y, y.clone())
    assert result == {"r2": 1.0, "fvu": 1e-12, "log10_fvu": pytest.approx(-12.0)}


def test_score_matches_compute_r2_for_zero_prediction():
    y = torch.tensor([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]])
    result = score(y, torch.zeros_like(y))
    assert result["r2"] == pytest.approx(0.0)
    assert result["fvu"] == pytest.approx(1.0)
    assert result["log10_fvu"] == pytest.approx(0.0)


def test_score_r2_and_fvu_are_consistent():
    torch.manual_seed(3)
    y = torch.randn(100, 4)
    pred = y + 0.3 * torch.randn(100, 4)
    result = score(y, pred)
    assert result["r2"] == pytest.approx(compute_r2(y, pred))
    assert result["fvu"] == pytest.approx(1.0 - result["r2"])
    assert result["log10_fvu"] == pytest.approx(math.log10(result["fvu"]))


def test_score_rejects_non_finite_predictions():
    y = torch.randn(10, 4)
    pred = y.clone()
    pred[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        score(y, pred)


def test_slope_on_toy_inputs():
    assert slope({2: 1.0, 3: 2.0, 4: 3.0, 6: 5.0, 8: 7.0}) == pytest.approx(1.0)
    assert slope({2: 1.0, 3: 1.5, 4: 2.0, 6: 3.0, 8: 4.0}) == pytest.approx(0.5)
    assert slope({2: -3.0, 3: -3.0, 4: -3.0, 6: -3.0, 8: -3.0}) == pytest.approx(0.0)


def test_slope_requires_two_depths():
    with pytest.raises(ValueError):
        slope({2: 1.0})


def test_generator_spec_is_json_serialisable():
    spec = generator_spec()
    assert json.loads(json.dumps(spec)) == spec
    assert spec["depth2"]["generator_seed"] == "seed*1_000_003+90_100"


# ---------------------------------------------------------------------------
# Step functions
# ---------------------------------------------------------------------------

def test_phase1_step_matches_manual_encoding(config):
    model = _substrate(config)
    torch.manual_seed(11)
    prev = torch.randn(7, 4)
    op = torch.tensor([0, 1, 2, 3, 4, 5, 0], dtype=torch.long)
    p = torch.randn(7, 4)
    manual = torch.cat(
        [prev, _onehot_block(op), p, _onehot_block(torch.full((7,), NONE_OP)), torch.zeros(7, 4)],
        dim=-1,
    )
    with torch.no_grad():
        expected = model(manual)
        got = phase1_step(model)(prev, op, p)
    assert got.shape == (7, 4)
    assert torch.allclose(got, expected, atol=1e-6)


def test_chain_predict_with_phase1_step_matches_manual_loop(config):
    model = _substrate(config)
    torch.manual_seed(5)
    n, depth = 6, 4
    ops = torch.randint(0, 6, (n, depth), dtype=torch.long)
    params = torch.randn(n, depth, 4)
    x = torch.randn(n, 4)
    cs = ChainSet(depth=depth, x=x, ops=ops, params=params, y=torch.zeros(n, 4))
    with torch.no_grad():
        prev = x
        for k in range(depth):
            enc = torch.cat(
                [prev, _onehot_block(ops[:, k]), params[:, k],
                 _onehot_block(torch.full((n,), NONE_OP)), torch.zeros(n, 4)],
                dim=-1,
            )
            prev = model(enc)
        expected = prev
    got = chain_predict(phase1_step(model), cs)
    assert torch.allclose(got, expected, atol=1e-6)


def test_phase1_direct_predict_joint_first_pair_then_chain(config):
    model = _substrate(config)
    torch.manual_seed(9)
    n = 5
    for depth in (2, 4):
        ops = torch.randint(0, 6, (n, depth), dtype=torch.long)
        params = torch.randn(n, depth, 4)
        x = torch.randn(n, 4)
        cs = ChainSet(depth=depth, x=x, ops=ops, params=params, y=torch.zeros(n, 4))
        with torch.no_grad():
            joint = torch.cat(
                [x, _onehot_block(ops[:, 0]), params[:, 0],
                 _onehot_block(ops[:, 1]), params[:, 1]],
                dim=-1,
            )
            prev = model(joint)
            for k in range(2, depth):
                enc = torch.cat(
                    [prev, _onehot_block(ops[:, k]), params[:, k],
                     _onehot_block(torch.full((n,), NONE_OP)), torch.zeros(n, 4)],
                    dim=-1,
                )
                prev = model(enc)
            expected = prev
        got = phase1_direct_predict(model, cs)
        assert torch.allclose(got, expected, atol=1e-6), depth


class _FakeSpecialist(nn.Module):
    """Returns a constant per-op value and records the encodings it receives."""

    def __init__(self, op: int) -> None:
        super().__init__()
        self.op = op
        self.received: list[torch.Tensor] = []

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        self.received.append(encoded.detach().clone())
        return torch.full((encoded.shape[0], 4), float(self.op + 1))


def test_specialist_step_routes_rows_to_the_matching_module():
    torch.manual_seed(2)
    n = 12
    op = torch.tensor([0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0], dtype=torch.long)
    prev = torch.randn(n, 4)
    p = torch.randn(n, 4)
    fakes = {k: _FakeSpecialist(k) for k in range(6)}
    out = specialist_step(fakes)(prev, op, p)

    for i in range(n):
        assert torch.all(out[i] == float(op[i]) + 1.0), i

    for k, module in fakes.items():
        rows = (op == k).nonzero(as_tuple=True)[0]
        assert len(module.received) == 1
        enc = module.received[0]
        assert enc.shape == (rows.numel(), 26)
        assert torch.equal(enc[:, :4], prev[rows])
        assert torch.equal(enc[:, 4:11].argmax(dim=-1), torch.full((rows.numel(),), k))
        assert torch.equal(enc[:, 11:15], p[rows])
        assert torch.equal(enc[:, 15:22].argmax(dim=-1), torch.full((rows.numel(),), NONE_OP))
        assert torch.all(enc[:, 22:26] == 0)


def test_specialist_step_requires_all_six_ops():
    fakes = {k: _FakeSpecialist(k) for k in range(5)}
    with pytest.raises(ValueError, match="ops 0..5"):
        specialist_step(fakes)


# ---------------------------------------------------------------------------
# Summary statistics and CLI (scripts/03b_eval_chains.py)
# ---------------------------------------------------------------------------

def _load_script():
    spec = importlib.util.spec_from_file_location("eval_chains_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_paired_stats_hand_computed_values():
    cli = _load_script()
    diffs = [-0.2, -0.1, 0.0, -0.3, -0.2]
    out = cli.paired_stats(diffs)
    mean = -0.16
    sd = math.sqrt(0.052 / 4)
    half = 2.131847 * sd / math.sqrt(5)
    assert out["n"] == 5
    assert out["mean"] == pytest.approx(mean)
    assert out["sd"] == pytest.approx(sd)
    assert out["ci90"][0] == pytest.approx(mean - half, rel=1e-5)
    assert out["ci90"][1] == pytest.approx(mean + half, rel=1e-5)
    assert out["df"] == 4
    assert 0.01 < out["p_one_sided"] < 0.03


def test_paired_stats_degenerate_inputs():
    cli = _load_script()
    assert cli.paired_stats([])["mean"] is None
    single = cli.paired_stats([-0.5])
    assert single["mean"] == pytest.approx(-0.5)
    assert single["sd"] is None and single["ci90"] is None and single["p_one_sided"] is None
    constant = cli.paired_stats([-0.1, -0.1, -0.1])
    assert constant["sd"] == pytest.approx(0.0)
    assert constant["p_one_sided"] == 0.0


def _fake_seed_result(seed: int, shift: float, with_specialist: bool) -> dict:
    def arm(offset: float) -> dict:
        depths = {str(d): {"r2": 0.9, "fvu": 0.1, "log10_fvu": -1.0 + offset + 0.1 * d}
                  for d in DEPTHS}
        return {"depths": depths, "slope": 0.1 + offset}

    arms = {"phase1_direct": arm(0.5), "phase1_chain": arm(0.0)}
    if with_specialist:
        arms["specialist_chain"] = arm(shift)
    return {
        "seed": seed,
        "git_sha": "test",
        "generator": generator_spec(),
        "n_per_depth": {str(d): (6000 if d == 2 else 2000) for d in DEPTHS},
        "specialist": {"available": with_specialist, "reason": "test"},
        "arms": arms,
    }


def test_summarize_means_sds_and_paired_differences():
    cli = _load_script()
    results = [_fake_seed_result(s, shift=-0.2 - 0.01 * s, with_specialist=True) for s in range(3)]
    summary = cli.summarize(results, sha="abc")
    assert summary["seeds"] == [0, 1, 2]
    assert summary["n_per_depth"]["2"] == 6000 and summary["n_per_depth"]["8"] == 2000
    assert set(summary["arms"]) == {"phase1_direct", "phase1_chain", "specialist_chain"}
    chain_d2 = summary["arms"]["phase1_chain"]["depths"]["2"]["log10_fvu"]
    assert chain_d2["n"] == 3
    assert chain_d2["mean"] == pytest.approx(-1.0 + 0.2)
    assert chain_d2["sd"] == pytest.approx(0.0)

    paired = summary["paired_specialist_minus_phase1_chain"]
    assert paired["seeds"] == [0, 1, 2]
    d2 = paired["2"]["log10_fvu"]
    assert d2["n"] == 3
    assert d2["mean"] == pytest.approx(-0.21)
    assert d2["per_seed"] == pytest.approx([-0.2, -0.21, -0.22])
    assert d2["sd"] == pytest.approx(0.01)
    assert d2["ci90"][0] < d2["mean"] < d2["ci90"][1]
    assert paired["slope"]["mean"] == pytest.approx(-0.21)
    json.dumps(summary, allow_nan=False)


def test_summarize_pairs_only_seeds_with_both_arms():
    cli = _load_script()
    results = [_fake_seed_result(0, -0.2, True), _fake_seed_result(1, -0.2, False)]
    summary = cli.summarize(results, sha="abc")
    assert summary["specialist_chain_seeds"] == [0]
    assert summary["arms"]["specialist_chain"]["seeds"] == [0]
    assert summary["paired_specialist_minus_phase1_chain"]["seeds"] == [0]
    assert summary["paired_specialist_minus_phase1_chain"]["2"]["log10_fvu"]["n"] == 1
    assert summary["paired_specialist_minus_phase1_chain"]["2"]["log10_fvu"]["sd"] is None


@pytest.fixture
def cli_env(tmp_path, config, monkeypatch):
    cli = _load_script()

    # The pinned legacy digest only exists for real artifacts; accept the fixture here.
    def _unpinned_load(path, *, seed, expected_sha256=None, map_location="cpu"):
        return torch.load(path, map_location=map_location, weights_only=False)

    monkeypatch.setattr(cli, "load_legacy_phase1_checkpoint", _unpinned_load)

    parent_dir = tmp_path / "checkpoints"
    parent_dir.mkdir()
    parent_path = parent_dir / "phase1_general_seed0.pt"
    torch.save({"config": config, "model_state_dict": _substrate(config, seed=7).state_dict()}, parent_path)
    return {"cli": cli, "tmp": tmp_path, "parent_dir": parent_dir, "parent_path": parent_path, "config": config}


def _write_e1(env: dict) -> tuple[Path, str]:
    masks = {
        "U": torch.arange(160) < 64,
        "G1": (torch.arange(160) >= 64) & (torch.arange(160) < 112),
        "G2": (torch.arange(160) >= 112) & (torch.arange(160) < 160),
    }
    mask_path = env["tmp"] / "mask_seed0.pt"
    torch.save(masks, mask_path)
    mask_sha = sha256_file(mask_path)
    e1 = env["tmp"] / "e1_selection.json"
    e1.write_text(json.dumps({"selected_masks_by_seed": [
        {"seed": 0, "mask_path": str(mask_path), "mask_sha256": mask_sha}]}))
    return e1, mask_sha


def _write_e2(env: dict, e1_mask_sha: str, epoch: int = 40) -> Path:
    cli = env["cli"]
    e2_dir = env["tmp"] / "e2"
    e2_dir.mkdir()
    e1_masks = torch.load(env["tmp"] / "mask_seed0.pt", weights_only=True)
    specialists = []
    for op in range(6):
        model = cli.Specialist(_substrate(env["config"], seed=7), e1_masks, op, 0)
        cp = e2_dir / f"seed0_op{op}_ep{epoch}.pt"
        save_checkpoint(
            cp,
            {"model_state_dict": model.state_dict(), "seed": 0, "op": op, "epoch": epoch,
             "mask_sha256": e1_mask_sha, "metrics": {}},
            config=env["config"], parent_checkpoint=env["parent_path"],
        )
        specialists.append({"op": op, "checkpoint_path": str(cp), "checkpoint_sha256": sha256_file(cp)})
    path = e2_dir / "selection.json"
    path.write_text(json.dumps({"seeds": [{"seed": 0, "selected": True, "epoch": epoch,
                                           "specialists": specialists}]}))
    return path


def test_load_e1_mask_rejects_digest_mismatch(cli_env):
    e1, _ = _write_e1(cli_env)
    data = json.loads(e1.read_text())
    data["selected_masks_by_seed"][0]["mask_sha256"] = "0" * 64
    e1.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="E1 mask SHA256 mismatch"):
        cli_env["cli"].load_e1_mask(e1, 0)


def test_load_seed_specialists_verifies_and_loads(cli_env):
    cli = cli_env["cli"]
    e1, mask_sha = _write_e1(cli_env)
    e2 = _write_e2(cli_env, mask_sha)
    parent = cli.load_parent(cli_env["parent_dir"], 0)
    entry = json.loads(e2.read_text())["seeds"][0]
    specialists = cli.load_seed_specialists(
        seed=0, parent=parent, e1_selection=e1, seed_entry=entry, e2_base=e2.parent,
    )
    assert sorted(specialists) == list(range(6))
    for op, module in specialists.items():
        assert isinstance(module, Specialist) and module.op == op
        assert not module.training

    # Loaded weights must match the saved checkpoint, not a fresh construction.
    ckpt = torch.load(entry["specialists"][3]["checkpoint_path"], weights_only=False)
    loaded = specialists[3].state_dict()
    for key, value in ckpt["model_state_dict"].items():
        assert torch.equal(loaded[key], value), key


def test_load_seed_specialists_rejects_checkpoint_digest_mismatch(cli_env):
    cli = cli_env["cli"]
    e1, mask_sha = _write_e1(cli_env)
    e2 = _write_e2(cli_env, mask_sha)
    parent = cli.load_parent(cli_env["parent_dir"], 0)
    entry = json.loads(e2.read_text())["seeds"][0]
    entry["specialists"][2]["checkpoint_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        cli.load_seed_specialists(
            seed=0, parent=parent, e1_selection=e1, seed_entry=entry, e2_base=e2.parent,
        )


def test_load_seed_specialists_rejects_wrong_identity(cli_env):
    cli = cli_env["cli"]
    e1, mask_sha = _write_e1(cli_env)
    e2 = _write_e2(cli_env, mask_sha, epoch=40)
    parent = cli.load_parent(cli_env["parent_dir"], 0)
    entry = json.loads(e2.read_text())["seeds"][0]
    entry["epoch"] = 25
    with pytest.raises(ValueError, match="epoch"):
        cli.load_seed_specialists(
            seed=0, parent=parent, e1_selection=e1, seed_entry=entry, e2_base=e2.parent,
        )


def test_e2_seed_entry_reasons(cli_env):
    cli = cli_env["cli"]
    missing = cli_env["tmp"] / "absent.json"
    assert cli.e2_seed_entry(missing, 0) == (None, "E2 selection file not found")
    path = cli_env["tmp"] / "e2_unselected.json"
    path.write_text(json.dumps({"seeds": [{"seed": 0, "selected": False}]}))
    assert cli.e2_seed_entry(path, 0) == (None, "seed not selected in E2 selection")


def test_main_without_e2_selection_writes_seed_and_summary(cli_env):
    cli = cli_env["cli"]
    out = cli_env["tmp"] / "out"
    rc = cli.main([
        "--seeds", "0",
        "--out", str(out),
        "--e2-selection", str(cli_env["tmp"] / "absent.json"),
        "--e1-selection", str(cli_env["tmp"] / "absent_e1.json"),
        "--parent-dir", str(cli_env["parent_dir"]),
    ])
    assert rc == 0
    seed0 = json.loads((out / "seed0.json").read_text())
    assert set(seed0["arms"]) == {"phase1_direct", "phase1_chain"}
    assert seed0["specialist"]["available"] is False
    assert seed0["n_per_depth"] == {"2": 6000, "3": 2000, "4": 2000, "6": 2000, "8": 2000}
    assert seed0["generator"]["amendment"] == "A1"
    for arm in seed0["arms"].values():
        assert set(arm["depths"]) == {"2", "3", "4", "6", "8"}
        for d in arm["depths"].values():
            assert set(d) == {"r2", "fvu", "log10_fvu"}
            assert d["fvu"] >= 1e-12
        assert math.isfinite(arm["slope"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["seeds"] == [0]
    assert summary["paired_specialist_minus_phase1_chain"]["seeds"] == []
    assert "specialist_chain" not in summary["arms"]
    assert summary["git_sha"] == seed0["git_sha"]


def test_main_with_selected_e2_runs_specialist_arm(cli_env):
    cli = cli_env["cli"]
    e1, mask_sha = _write_e1(cli_env)
    e2 = _write_e2(cli_env, mask_sha)
    out = cli_env["tmp"] / "out_e2"
    rc = cli.main([
        "--seeds", "0",
        "--out", str(out),
        "--e2-selection", str(e2),
        "--e1-selection", str(e1),
        "--parent-dir", str(cli_env["parent_dir"]),
    ])
    assert rc == 0
    seed0 = json.loads((out / "seed0.json").read_text())
    assert set(seed0["arms"]) == {"phase1_direct", "phase1_chain", "specialist_chain"}
    assert seed0["specialist"] == {"available": True, "reason": "selected", "epoch": 40}
    summary = json.loads((out / "summary.json").read_text())
    assert summary["specialist_chain_seeds"] == [0]
    assert summary["paired_specialist_minus_phase1_chain"]["seeds"] == [0]
    assert summary["paired_specialist_minus_phase1_chain"]["2"]["log10_fvu"]["n"] == 1


def test_main_rejects_duplicate_seeds(cli_env):
    cli = cli_env["cli"]
    with pytest.raises(SystemExit):
        cli.main(["--seeds", "0", "0", "--out", str(cli_env["tmp"] / "x")])
