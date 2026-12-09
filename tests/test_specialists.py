from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch
import yaml

from bhna.freeze import assert_parent_state, capture_parent_state
from bhna.specialists import (
    ALLOCATION_A4,
    ALLOCATIONS,
    OP_DOMAIN,
    PRIVATE_WIDTH,
    Specialist,
    private_slice,
)
from bhna.substrate import BHNASubstrate

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "bhna_v1.yaml"
SEED = 3
NUM_LAYERS = 2


# Note: substrates are rebuilt from config rather than deep-copied. Deep-copying a
# BHNASubstrate drops the per-parameter gradient hooks that enforce trainable_mask.
@pytest.fixture(scope="module")
def config() -> dict:
    with open(CONFIG_PATH) as handle:
        return yaml.safe_load(handle)


@pytest.fixture
def masks() -> dict[str, torch.Tensor]:
    out = {k: torch.zeros(160, dtype=torch.bool) for k in ("U", "G1", "G2")}
    out["U"][0:64] = True
    out["G1"][64:112] = True
    out["G2"][112:160] = True
    return out


def _fresh(config: dict) -> BHNASubstrate:
    torch.manual_seed(0)
    return BHNASubstrate(config)


def _make(config: dict, masks, op: int, seed: int = SEED, **kwargs) -> Specialist:
    return Specialist(_fresh(config), masks, op, seed, **kwargs)


def _encoded(n: int = 32, seed: int = 11) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, 26, generator=gen)


def _private_one_hot(spec: Specialist) -> torch.Tensor:
    out = torch.zeros(512)
    out[spec.private_start : spec.private_end] = 1
    return out


def test_active_mask_count_and_domain_per_op(config, masks):
    for op in range(6):
        spec = _make(config, masks, op)
        active = spec.active_mask
        assert active.dtype == torch.float32
        assert tuple(active.shape) == (512,)
        assert int(active.sum().item()) == 152
        assert spec.domain == OP_DOMAIN[op]
        expected = torch.zeros(512)
        expected[0:64] = 1
        dom = (64, 112) if OP_DOMAIN[op] == "G1" else (112, 160)
        expected[dom[0] : dom[1]] = 1
        start, end = private_slice(op)
        expected[start:end] = 1
        assert torch.equal(active, expected)


def test_domain_mapping_matches_contract():
    assert OP_DOMAIN == {0: "G1", 1: "G1", 2: "G1", 3: "G2", 4: "G2", 5: "G2"}
    assert PRIVATE_WIDTH == 40


def test_private_slice_bounds_and_disjointness():
    slices = [private_slice(op) for op in range(6)]
    assert slices == [(160 + 40 * k, 200 + 40 * k) for k in range(6)]
    for (_, a1), (b0, _) in zip(slices, slices[1:]):
        assert a1 == b0
    assert slices[-1][1] == 400


def test_private_attributes_match_slice(config, masks):
    for op in range(6):
        spec = _make(config, masks, op)
        assert (spec.private_start, spec.private_end) == private_slice(op)
        assert spec.op == op and spec.seed == SEED


def test_copied_rows_equal_source_rows_and_scaled_columns(config, masks):
    ref = _fresh(config)
    spec = Specialist(_fresh(config), masks, 4, SEED, outgoing_scale=0.1)
    src = spec.source_units
    assert src.dtype == torch.int64 and tuple(src.shape) == (20,)
    candidates = set(torch.nonzero(masks["U"] | masks[spec.domain]).flatten().tolist())
    assert all(int(s) in candidates for s in src.tolist())
    assert len(set(src.tolist())) == 20
    ps = spec.private_start
    for idx in range(NUM_LAYERS):
        layer_new = spec.substrate.layers[idx]
        layer_ref = ref.layers[idx]
        for i, s in enumerate(src.tolist()):
            j = ps + i
            assert torch.equal(layer_new.W1[j], layer_ref.W1[s])
            assert torch.equal(layer_new.b1[j], layer_ref.b1[s])
            assert torch.allclose(layer_new.W2[:, j], 0.1 * layer_ref.W2[:, s], rtol=1e-6, atol=1e-7)


def test_reinitialized_half_respects_bounds(config, masks):
    spec = _make(config, masks, op=2)
    ps, pe = spec.private_start, spec.private_end
    bound_w1 = 1 / math.sqrt(64)
    bound_w2 = 0.1 / math.sqrt(512)
    for layer in spec.substrate.layers:
        w1_fresh = layer.W1[ps + 20 : pe].detach()
        w2_fresh = layer.W2[:, ps + 20 : pe].detach()
        assert float(w1_fresh.abs().max()) <= bound_w1
        assert float(w2_fresh.abs().max()) <= bound_w2
        assert float(w1_fresh.std()) > 0
        assert float(w2_fresh.std()) > 0
        assert torch.equal(layer.b1[ps + 20 : pe].detach(), torch.zeros(20))


def test_non_private_coordinates_untouched_by_init(config, masks):
    ref_state = dict(_fresh(config).named_parameters())
    spec = _make(config, masks, op=1)
    ps, pe = spec.private_start, spec.private_end
    keep = torch.ones(512, dtype=torch.bool)
    keep[ps:pe] = False
    for name, p in spec.substrate.named_parameters():
        before = ref_state[name].detach()
        cur = p.detach()
        if name.startswith("layers.") and name.endswith(".W1"):
            assert torch.equal(cur[keep], before[keep]), name
        elif name.startswith("layers.") and name.endswith(".b1"):
            assert torch.equal(cur[keep], before[keep]), name
        elif name.startswith("layers.") and name.endswith(".W2"):
            assert torch.equal(cur[:, keep], before[:, keep]), name
        else:
            assert torch.equal(cur, before), name


def test_init_deterministic_for_same_seed_and_op(config, masks):
    a = _make(config, masks, op=5, seed=7)
    b = _make(config, masks, op=5, seed=7)
    assert torch.equal(a.source_units, b.source_units)
    for (na, pa), (nb, pb) in zip(a.substrate.named_parameters(), b.substrate.named_parameters()):
        assert na == nb
        assert torch.equal(pa, pb), na


def test_init_differs_across_ops(config, masks):
    a = _make(config, masks, op=0)
    b = _make(config, masks, op=1)
    ps_a, pe_a = a.private_start, a.private_end
    ps_b, pe_b = b.private_start, b.private_end
    diff = a.substrate.layers[0].W1.detach()[ps_a + 20 : pe_a] - b.substrate.layers[0].W1.detach()[ps_b + 20 : pe_b]
    assert float(diff.abs().max()) > 0


def test_anchor_identical_across_ops_for_same_seed(config, masks):
    anchors = [_make(config, masks, op=op, seed=SEED).anchor for op in range(6)]
    for anchor in anchors[1:]:
        assert torch.equal(anchor.Q, anchors[0].Q)
        assert torch.equal(anchor.norm.weight, anchors[0].norm.weight)
        assert torch.equal(anchor.norm.bias, anchors[0].norm.bias)
    other = _make(config, masks, op=0, seed=SEED + 1).anchor
    assert not torch.equal(other.Q, anchors[0].Q)


def test_allowed_masks_keys_and_shapes(config, masks):
    spec = _make(config, masks, op=3)
    allowed = spec.allowed_masks()
    expected_keys = {f"substrate.layers.{idx}.{p}" for idx in range(NUM_LAYERS) for p in ("W1", "b1", "W2")}
    assert set(allowed.keys()) == expected_keys
    ps, pe = spec.private_start, spec.private_end
    for idx in range(NUM_LAYERS):
        w1 = allowed[f"substrate.layers.{idx}.W1"]
        b1 = allowed[f"substrate.layers.{idx}.b1"]
        w2 = allowed[f"substrate.layers.{idx}.W2"]
        assert w1.dtype == torch.bool and tuple(w1.shape) == (512, 64)
        assert b1.dtype == torch.bool and tuple(b1.shape) == (512,)
        assert w2.dtype == torch.bool and tuple(w2.shape) == (64, 512)
        assert int(w1.sum()) == 40 * 64
        assert int(b1.sum()) == 40
        assert int(w2.sum()) == 64 * 40
        assert bool(w1[ps:pe].all()) and not bool(w1[:ps].any()) and not bool(w1[pe:].any())
        assert bool(w2[:, ps:pe].all()) and not bool(w2[:, :ps].any())


def test_freezing_state(config, masks):
    spec = _make(config, masks, op=0)
    sub = spec.substrate
    for module in (sub.input_stem, sub.readout, sub.V_FFN, sub.H_FFN, spec.anchor):
        assert all(not p.requires_grad for p in module.parameters())
    assert not sub.alpha_V.requires_grad and not sub.alpha_H.requires_grad
    for layer in sub.layers:
        assert not layer.norm.weight.requires_grad and not layer.norm.bias.requires_grad
        assert layer.W1.requires_grad and layer.b1.requires_grad and layer.W2.requires_grad
        assert torch.equal(layer.trainable_mask, _private_one_hot(spec))
    trainable = {n for n, p in spec.named_parameters() if p.requires_grad}
    assert trainable == set(spec.allowed_masks().keys())


def test_forward_matches_substrate_with_active_mask(config, masks):
    spec = _make(config, masks, op=4)
    enc = _encoded()
    with torch.no_grad():
        ours = spec.forward(enc)
        ref = spec.substrate(enc, mask=spec.active_mask)
    assert ours.shape == (32, 4)
    assert torch.allclose(ours, ref, atol=1e-6)


def test_latent_matches_manual_stack_and_readout(config, masks):
    spec = _make(config, masks, op=0)
    enc = _encoded()
    with torch.no_grad():
        h = spec.latent(enc)
        z = spec.substrate.input_stem(enc)
        for layer in spec.substrate.layers:
            z = layer(z, spec.active_mask)
        assert h.shape == (32, 64)
        assert torch.equal(h, z)
        assert torch.allclose(spec.substrate.readout(h), spec.forward(enc), atol=1e-6)


def test_forward_with_anchor_shapes_and_norm(config, masks):
    spec = _make(config, masks, op=5)
    enc = _encoded(n=64)
    with torch.no_grad():
        y, a = spec.forward_with_anchor(enc)
    assert y.shape == (64, 4)
    assert a.shape == (64, 64)
    assert torch.allclose(y, spec.forward(enc), atol=1e-6)
    norms = a.norm(dim=-1)
    assert torch.all((norms - 8.0).abs() <= 0.01 * 8.0), norms


def test_training_moves_only_private_coordinates(config, masks):
    spec = _make(config, masks, op=2)
    snapshot = capture_parent_state(spec)
    trainable = [p for p in spec.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=0.003, weight_decay=0.0)
    gen = torch.Generator().manual_seed(5)
    enc = _encoded(n=64, seed=9)
    target = torch.randn(64, 4, generator=gen)
    loss_fn = torch.nn.MSELoss()
    for _ in range(5):
        opt.zero_grad()
        loss = loss_fn(spec.forward(enc), target)
        loss.backward()
        opt.step()

    assert_parent_state(spec, snapshot, masks=spec.allowed_masks())

    ps, pe = spec.private_start, spec.private_end
    for idx in range(NUM_LAYERS):
        layer = spec.substrate.layers[idx]
        assert not torch.equal(layer.W1.detach()[ps:pe], snapshot[f"substrate.layers.{idx}.W1"][ps:pe])
        assert not torch.equal(layer.W2.detach()[:, ps:pe], snapshot[f"substrate.layers.{idx}.W2"][:, ps:pe])

    with pytest.raises(AssertionError):
        assert_parent_state(spec, snapshot)


def test_invalid_op_raises(config, masks):
    for bad in (-1, 6, 99):
        with pytest.raises(ValueError):
            _make(config, masks, op=bad)
    with pytest.raises(ValueError):
        _make(config, masks, op=True)


def test_invalid_masks_raise(config, masks):
    missing = {k: v for k, v in masks.items() if k != "G2"}
    with pytest.raises(ValueError):
        _make(config, missing, op=0)
    extra = dict(masks, G3=masks["G2"].clone())
    with pytest.raises(ValueError):
        _make(config, extra, op=0)
    with pytest.raises(ValueError):
        _make(config, {**masks, "U": masks["U"][:159]}, op=0)
    with pytest.raises(ValueError):
        _make(config, {**masks, "G1": masks["G1"].float()}, op=0)


def test_nonzero_reserve_gate_rejected(config, masks):
    cfg = copy.deepcopy(config)
    cfg["model"]["alpha_V"] = 0.1
    with pytest.raises(ValueError):
        Specialist(BHNASubstrate(cfg), masks, 0, SEED)


def test_latent_rejects_gate_changed_after_init(config, masks):
    spec = _make(config, masks, op=1)
    with torch.no_grad():
        spec.substrate.alpha_H.fill_(0.5)
    with pytest.raises(ValueError):
        spec.latent(_encoded())


def test_active_counts_match_substrate(config, masks):
    spec = _make(config, masks, op=0)
    active_params, total_params, active_flops = spec.active_counts()
    ref_active, ref_total = spec.substrate.count_params(spec.active_mask)
    assert (active_params, total_params) == (ref_active, ref_total)
    assert active_flops == spec.substrate.count_active_flops(spec.active_mask)
    assert all(isinstance(v, int) for v in (active_params, total_params, active_flops))


def test_private_none_matches_explicit_e2_slice(config, masks):
    for op in range(6):
        a = _make(config, masks, op=op, seed=SEED)
        b = _make(config, masks, op=op, seed=SEED, private=private_slice(op))
        assert torch.equal(a.active_mask, b.active_mask)
        assert torch.equal(a.source_units, b.source_units)
        for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
            assert na == nb
            assert torch.equal(pa, pb), na


def test_a4_allocation_active_counts_and_allowed_masks(config, masks):
    assert ALLOCATIONS == {"e2": None, "a4": ALLOCATION_A4}
    for op in range(6):
        ps, pe = ALLOCATION_A4[op]
        width = pe - ps
        spec = _make(config, masks, op=op, private=(ps, pe))
        assert (spec.private_start, spec.private_end) == (ps, pe)
        assert spec.source_units.shape == (width // 2,)
        expected_active = 132 if op <= 3 else 192
        assert int(spec.active_mask.sum().item()) == expected_active
        allowed = spec.allowed_masks()
        for idx in range(NUM_LAYERS):
            w1 = allowed[f"substrate.layers.{idx}.W1"]
            b1 = allowed[f"substrate.layers.{idx}.b1"]
            w2 = allowed[f"substrate.layers.{idx}.W2"]
            assert int(w1.sum()) == width * 64
            assert int(b1.sum()) == width
            assert int(w2.sum()) == 64 * width
            assert bool(w1[ps:pe].all()) and not bool(w1[:ps].any()) and not bool(w1[pe:].any())
            assert bool(w2[:, ps:pe].all()) and not bool(w2[:, :ps].any()) and not bool(w2[:, pe:].any())


@pytest.mark.parametrize(
    "bad_private",
    [
        (159, 180),
        (160, 401),
        (200, 200),
        (220, 200),
        (160,),
        (160, 180, 200),
        (True, 180),
        (160, False),
    ],
)
def test_invalid_private_range_raises(config, masks, bad_private):
    with pytest.raises(ValueError):
        _make(config, masks, op=0, private=bad_private)


def test_a4_adamw_steps_preserve_parent_outside_private_slice(config, masks):
    for op in (0, 4):
        spec = _make(config, masks, op=op, private=ALLOCATION_A4[op])
        parent = capture_parent_state(spec)
        opt = torch.optim.AdamW([p for p in spec.parameters() if p.requires_grad], lr=0.01, weight_decay=0.0)
        x = _encoded(16, seed=10 + op)
        for _ in range(3):
            opt.zero_grad()
            loss = spec(x).pow(2).mean()
            loss.backward()
            opt.step()
        assert_parent_state(spec, parent, masks=spec.allowed_masks())
