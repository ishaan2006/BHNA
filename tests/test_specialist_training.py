from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from bhna.anchor import CanonicalInterfaceAnchor
from bhna.data import apply_op
from bhna.specialist_training import make_atomic_stream, train_one
from bhna.substrate import BHNASubstrate

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "bhna_v1.yaml"
TEST_CFG = {"epochs": 3, "n_train": 512, "n_eval": 128, "checkpoints": (1, 3)}
REQUIRED_METRICS = {
    "val_atomic_r2",
    "eval_atomic_r2",
    "val_atomic_mse",
    "anchored_norm",
    "train_loss",
    "lr",
    "freeze_check",
}
REQUIRED_STATE = {"model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "epoch"}


def _silent(_msg: str) -> None:
    return None


def _load_config() -> dict:
    with CONFIG_PATH.open() as f:
        return yaml.safe_load(f)


class PrivateSliceModel(nn.Module):
    """Fake specialist: BHNA substrate with only one private slice trainable.

    Satisfies the specialist interface used by ``train_one``: named parameters,
    ``allowed_masks()``, ``forward(enc)`` and ``forward_with_anchor(enc)``.
    """

    def __init__(self, op: int) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)  # identical init across instances
            self.substrate = BHNASubstrate(_load_config())
        self.anchor = CanonicalInterfaceAnchor(dim=64, seed=0)
        self.op = op
        self.lo = 160 + 40 * op
        self.hi = self.lo + 40

        self.substrate.requires_grad_(False)
        for layer in self.substrate.layers:
            layer.W1.requires_grad_(True)
            layer.b1.requires_grad_(True)
            layer.W2.requires_grad_(True)
        trainable = torch.zeros(self.substrate.d_substrate)
        trainable[self.lo : self.hi] = 1.0
        self.substrate.set_trainable_mask(trainable)

        active = torch.zeros(self.substrate.d_substrate)
        active[:160] = 1.0
        active[self.lo : self.hi] = 1.0
        self.register_buffer("active_mask", active)

    def allowed_masks(self) -> dict[str, torch.Tensor]:
        rows = torch.zeros(self.substrate.d_substrate, dtype=torch.bool)
        rows[self.lo : self.hi] = True
        d_model = self.substrate.d_model
        out: dict[str, torch.Tensor] = {}
        for i in range(self.substrate.num_layers):
            out[f"substrate.layers.{i}.W1"] = rows[:, None].expand(-1, d_model).clone()
            out[f"substrate.layers.{i}.b1"] = rows.clone()
            out[f"substrate.layers.{i}.W2"] = rows[None, :].expand(d_model, -1).clone()
        return out

    def latent(self, enc: torch.Tensor) -> torch.Tensor:
        z = self.substrate.input_stem(enc)
        for layer in self.substrate.layers:
            z = layer(z, self.active_mask)
        return z

    def forward(self, enc: torch.Tensor) -> torch.Tensor:
        return self.substrate.readout(self.latent(enc))

    def forward_with_anchor(self, enc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.latent(enc)
        return self.substrate.readout(h), self.anchor(h)


class LyingModel(PrivateSliceModel):
    """allowed_masks omits readout.weight, but the optimizer still updates it."""

    def __init__(self, op: int) -> None:
        super().__init__(op)
        self.substrate.readout.weight.requires_grad_(True)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().view(torch.int32)


def test_make_atomic_stream_is_deterministic():
    enc_a, y_a = make_atomic_stream(2, 0, "train", 64)
    enc_b, y_b = make_atomic_stream(2, 0, "train", 64)
    assert torch.equal(enc_a, enc_b)
    assert torch.equal(y_a, y_b)


def test_make_atomic_stream_shapes_and_encoding():
    op = 4
    enc, y = make_atomic_stream(op, 1, "val", 50)
    assert enc.shape == (50, 26)
    assert y.shape == (50, 4)
    assert enc.dtype == torch.float32 and y.dtype == torch.float32
    assert enc.device.type == "cpu" and y.device.type == "cpu"
    x = enc[:, :4]
    assert torch.equal(enc[:, 4:11].argmax(dim=-1), torch.full((50,), op))
    assert torch.equal(enc[:, 15:22].argmax(dim=-1), torch.full((50,), 6))
    assert torch.equal(enc[:, 22:26], torch.zeros(50, 4))
    assert torch.equal(y, apply_op(op, x, enc[:, 11:15]))


def test_streams_differ_across_splits_and_ops():
    train, _ = make_atomic_stream(0, 0, "train", 32)
    val, _ = make_atomic_stream(0, 0, "val", 32)
    evl, _ = make_atomic_stream(0, 0, "eval", 32)
    assert not torch.equal(train, val)
    assert not torch.equal(train, evl)
    assert not torch.equal(val, evl)
    other_op, _ = make_atomic_stream(1, 0, "train", 32)
    assert not torch.equal(train, other_op)


@pytest.mark.parametrize("split", ["test", "", "Train"])
def test_make_atomic_stream_rejects_unknown_split(split):
    with pytest.raises(ValueError):
        make_atomic_stream(0, 0, split, 8)


def test_on_checkpoint_called_at_configured_epochs_with_required_keys():
    model = PrivateSliceModel(op=1)
    calls: list[tuple[int, dict, dict]] = []
    logs: list[str] = []
    results = train_one(
        model,
        1,
        0,
        "cpu",
        lambda epoch, metrics, state: calls.append((epoch, metrics, state)),
        log=logs.append,
        _test_config=TEST_CFG,
    )

    assert [c[0] for c in calls] == [1, 3]
    assert [r["epoch"] for r in results] == [1, 3]
    assert len(logs) == 3
    for epoch, metrics, state in calls:
        assert REQUIRED_METRICS <= set(metrics)
        assert set(state) == REQUIRED_STATE
        assert state["epoch"] == epoch
        assert metrics["freeze_check"] == {"first_update": True, "checkpoint": True}
        assert metrics["val_atomic_mse"] >= 0.0
        assert metrics["anchored_norm"] > 0.0
    # Cosine schedule with T_max=3: lr used in epoch 1 is the base rate,
    # and in epoch 3 it is 0.003 * (1 + cos(2*pi/3)) / 2.
    assert results[0]["lr"] == pytest.approx(0.003)
    assert results[1]["lr"] == pytest.approx(0.00075, rel=1e-6)


def test_frozen_coordinates_bitwise_unchanged_and_private_slice_trains():
    op = 3
    model = PrivateSliceModel(op)
    reference = PrivateSliceModel(op)  # identical init = parent state
    train_one(model, op, 0, "cpu", lambda *_: None, log=_silent, _test_config=TEST_CFG)

    params_after = dict(model.named_parameters())
    params_before = dict(reference.named_parameters())
    masks = model.allowed_masks()
    for name, before in params_before.items():
        after = params_after[name].detach()
        before = before.detach()
        if name not in masks:
            assert torch.equal(_bits(after), _bits(before)), name
            continue
        protected = ~masks[name]
        assert torch.equal(_bits(after[protected]), _bits(before[protected])), name
        assert not torch.equal(after[masks[name]], before[masks[name]]), name


def test_allowed_mask_lie_triggers_freeze_assertion():
    model = LyingModel(op=0)
    with pytest.raises(AssertionError, match="first update"):
        train_one(model, 0, 0, "cpu", lambda *_: None, log=_silent, _test_config=TEST_CFG)


def test_resume_matches_straight_run_bitwise():
    op, seed = 2, 0
    straight = PrivateSliceModel(op)
    straight_states: dict[int, dict] = {}
    train_one(
        straight,
        op,
        seed,
        "cpu",
        lambda epoch, _m, state: straight_states.__setitem__(epoch, state),
        log=_silent,
        _test_config=TEST_CFG,
    )
    assert set(straight_states) == {1, 3}

    # Deep-copied checkpoint: epoch-1 state must not be mutated by epochs 2-3.
    key = "substrate.layers.0.W1"
    assert not torch.equal(
        straight_states[1]["model_state_dict"][key], straight_states[3]["model_state_dict"][key]
    )

    resumed = PrivateSliceModel(op)
    resumed_states: dict[int, dict] = {}
    resumed_results = train_one(
        resumed,
        op,
        seed,
        "cpu",
        lambda epoch, _m, state: resumed_states.__setitem__(epoch, state),
        resume=straight_states[1],
        log=_silent,
        _test_config=TEST_CFG,
    )
    assert [r["epoch"] for r in resumed_results] == [3]

    final_straight = straight.state_dict()
    final_resumed = resumed.state_dict()
    assert final_straight.keys() == final_resumed.keys()
    for name in final_straight:
        assert torch.equal(final_straight[name], final_resumed[name]), name
    for name in straight_states[3]["model_state_dict"]:
        assert torch.equal(
            straight_states[3]["model_state_dict"][name],
            resumed_states[3]["model_state_dict"][name],
        ), name


def test_gradient_hooks_removed_after_return():
    op = 5
    model = PrivateSliceModel(op)
    masked = {n: p for n, p in model.named_parameters() if n in model.allowed_masks()}
    before = {n: len(p._backward_hooks or {}) for n, p in masked.items()}
    hook_counts_during: list[dict[str, int]] = []

    def _log(_msg: str) -> None:
        hook_counts_during.append({n: len(p._backward_hooks or {}) for n, p in masked.items()})

    train_one(model, op, 0, "cpu", lambda *_: None, log=_log, _test_config=TEST_CFG)

    # Our hooks are present while training runs (one more per masked parameter).
    assert hook_counts_during and all(
        c[n] == before[n] + 1 for c in hook_counts_during for n in masked
    )
    after = {n: len(p._backward_hooks or {}) for n, p in masked.items()}
    assert after == before


@pytest.mark.parametrize(
    "bad_cfg",
    [
        {"epochs": 3, "checkpoints": (4,)},
        {"epochs": 3, "checkpoints": (0,)},
        {"epochs": 3, "unknown_key": 1},
    ],
)
def test_invalid_test_config_is_rejected(bad_cfg):
    model = PrivateSliceModel(op=0)
    with pytest.raises(ValueError):
        train_one(model, 0, 0, "cpu", lambda *_: None, log=_silent, _test_config=bad_cfg)
