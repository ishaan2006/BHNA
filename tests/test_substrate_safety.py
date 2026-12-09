"""Unit and Phase 3 parameter-safety tests for bhna.substrate (F8, F9, F10)."""

from __future__ import annotations

import ast
import copy
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from bhna.substrate import (
    BHNASubstrate,
    CANONICAL_IN_DIM,
    NONE_OP,
    NUM_OP_CLASSES,
    MaskedFFNLayer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "bhna_v1.yaml"


def _load_base_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _make_calibrated_config(general_end: int = 256) -> dict:
    cfg = _load_base_config()
    fixed_tail = 352
    d_substrate = general_end + fixed_tail
    cfg["model"]["d_substrate"] = d_substrate
    cfg["model"]["total_neuron_budget"] = d_substrate + int(cfg["model"]["reserve_units"])
    cfg["slices"]["general_active"] = [0, general_end]
    cfg["slices"]["S1_priv"] = [general_end, general_end + 40]
    cfg["slices"]["S2_priv"] = [general_end + 40, general_end + 80]
    cfg["slices"]["S3_priv"] = [general_end + 80, general_end + 120]
    cfg["slices"]["S4_priv"] = [general_end + 120, general_end + 160]
    cfg["slices"]["S5_priv"] = [general_end + 160, general_end + 200]
    cfg["slices"]["S6_priv"] = [general_end + 200, general_end + 240]
    cfg["slices"]["D_lin_priv"] = [general_end + 240, general_end + 296]
    cfg["slices"]["D_vec_priv"] = [general_end + 296, general_end + 352]
    return cfg


def _local_encode_26d(
    x: torch.Tensor,
    op1: int | torch.Tensor,
    p1: torch.Tensor,
    op2: int | torch.Tensor,
    p2: torch.Tensor,
) -> torch.Tensor:
    op1_t = torch.as_tensor(op1, dtype=torch.long, device=x.device)
    op2_t = torch.as_tensor(op2, dtype=torch.long, device=x.device)
    oh1 = F.one_hot(op1_t, num_classes=NUM_OP_CLASSES).to(dtype=x.dtype)
    oh2 = F.one_hot(op2_t, num_classes=NUM_OP_CLASSES).to(dtype=x.dtype)
    if x.ndim > 1 and oh1.ndim == 1:
        oh1 = oh1.expand(*x.shape[:-1], NUM_OP_CLASSES)
    if x.ndim > 1 and oh2.ndim == 1:
        oh2 = oh2.expand(*x.shape[:-1], NUM_OP_CLASSES)
    return torch.cat([x, oh1, p1, oh2, p2], dim=-1)


def _assert_no_bhna_data_import(source: str, filename: str, is_substrate: bool) -> None:
    tree = ast.parse(source, filename=filename)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "bhna.data" and not alias.name.startswith("bhna.data."), (
                    f"{filename}:{node.lineno} imports {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod != "bhna.data" and not mod.startswith("bhna.data."), (
                f"{filename}:{node.lineno} imports from {mod}"
            )
            if is_substrate and node.level >= 1 and (mod == "data" or mod.startswith("data.")):
                raise AssertionError(
                    f"{filename}:{node.lineno} relatively imports from {'.' * node.level}{mod}"
                )
            if (is_substrate and node.level >= 1 and mod == "") or mod == "bhna":
                for alias in node.names:
                    assert alias.name != "data", (
                        f"{filename}:{node.lineno} imports data via {mod or '.'}"
                    )


def test_substrate_and_tests_do_not_import_bhna_data() -> None:
    substrate_path = REPO_ROOT / "bhna" / "substrate.py"
    test_path = Path(__file__).resolve()
    for py_path, is_substrate in ((substrate_path, True), (test_path, False)):
        _assert_no_bhna_data_import(
            py_path.read_text(encoding="utf-8"),
            py_path.name,
            is_substrate=is_substrate,
        )

    # Negative-control checks on the AST helper across direct, lazy, and relative import forms.
    synthetic_violations = [
        ("import bhna.data", True),
        ("import bhna.data as d", True),
        ("import bhna.data.helpers", True),
        ("from bhna.data import apply_op", True),
        ("from bhna.data.sub import x", True),
        ("from bhna import data", True),
        ("from bhna import data as d", True),
        ("def f():\n    import bhna.data", True),
        ("from . import data", True),
        ("from . import data as d", True),
        ("from .data import apply_op", True),
        ("from .data.sub import apply_op", True),
        ("def lazy():\n    from .data import apply_op", True),
        ("from ..bhna import data", False),
        ("from ..bhna.data import apply_op", False),
    ]
    for bad_src, is_sub in synthetic_violations:
        with pytest.raises(AssertionError):
            _assert_no_bhna_data_import(bad_src, "<synthetic>", is_substrate=is_sub)

    # Positive control: unrelated or sibling non-data imports pass cleanly.
    _assert_no_bhna_data_import(
        "from bhna.substrate import BHNASubstrate\nfrom . import utils\nfrom .other import helper\n",
        "<synthetic_ok>",
        is_substrate=True,
    )

    probe_code = "\n".join(
        [
            "import importlib.util, pathlib, sys, torch, yaml",
            "import bhna.substrate as sub",
            "assert 'bhna.data' not in sys.modules",
            "cfg = yaml.safe_load(pathlib.Path('configs/bhna_v1.yaml').read_text(encoding='utf-8'))",
            "m = sub.BHNASubstrate(cfg)",
            "x = torch.randn(2, 4); p = torch.randn(2, 4)",
            "_ = m.forward_autoregressive_depth3(x, 0, p, 1, p, 2, p)",
            "assert 'bhna.data' not in sys.modules",
            "spec = importlib.util.spec_from_file_location('isolated_sub_test', pathlib.Path('tests/test_substrate_safety.py'))",
            "assert spec is not None and spec.loader is not None",
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)",
            "assert 'bhna.data' not in sys.modules",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_masked_ffn_layer_shapes_activations_and_errors() -> None:
    for act in ("gelu", "relu", "silu", "tanh"):
        layer = MaskedFFNLayer(d_model=64, d_substrate=512, activation=act)
        assert isinstance(layer.norm, nn.LayerNorm)
        assert tuple(layer.W1.shape) == (512, 64)
        assert tuple(layer.b1.shape) == (512,)
        assert tuple(layer.W2.shape) == (64, 512)
        assert tuple(layer.trainable_mask.shape) == (512,)
        assert torch.all(layer.trainable_mask == 1.0)
        out = layer(torch.randn(5, 64), torch.ones(512))
        assert out.shape == (5, 64)
        assert torch.isfinite(out).all()

    with pytest.raises(ValueError):
        MaskedFFNLayer(d_model=64, d_substrate=512, activation="swish_invalid")
    with pytest.raises(ValueError):
        MaskedFFNLayer(d_model=0, d_substrate=512, activation="gelu")
    with pytest.raises(ValueError):
        MaskedFFNLayer(d_model=64, d_substrate=-1, activation="gelu")

    layer = MaskedFFNLayer(d_model=64, d_substrate=512, activation="gelu")
    with pytest.raises(ValueError):
        layer(torch.randn(4, 63), torch.ones(512))
    with pytest.raises(ValueError):
        layer(torch.randn(4, 64), torch.ones(511))
    with pytest.raises(ValueError):
        layer(torch.randn(4, 64), torch.ones(2, 512))


def test_masked_ffn_forward_isolation_dims_and_float64() -> None:
    torch.manual_seed(7)
    layer = MaskedFFNLayer(d_model=16, d_substrate=32, activation="gelu")

    # Zero active_mask returns exact residual z and zero activations.
    z2 = torch.randn(6, 16)
    out_zero, acts_zero = layer(z2, torch.zeros(32), return_acts=True)
    assert torch.allclose(out_zero, z2, rtol=0.0, atol=0.0)
    assert torch.all(acts_zero == 0.0)

    # Inactive weights do not affect output at all.
    active = torch.zeros(32)
    active[8:20] = 1.0
    out_ref, acts_ref = layer(z2, active, return_acts=True)
    assert torch.all(acts_ref[:, :8] == 0.0)
    assert torch.all(acts_ref[:, 20:] == 0.0)
    assert torch.count_nonzero(acts_ref[:, 8:20]).item() > 0

    with torch.no_grad():
        layer.W1[:8].add_(10.0)
        layer.W1[20:].add_(-10.0)
        layer.b1[:8].add_(5.0)
        layer.b1[20:].add_(-5.0)
        layer.W2[:, :8].add_(3.0)
        layer.W2[:, 20:].add_(-3.0)
    out_after = layer(z2, active)
    assert torch.allclose(out_ref, out_after, rtol=0.0, atol=0.0)

    # 1D, 2D, 3D, and per-sample broadcastable active_mask.
    out_1d, acts_1d = layer(torch.randn(16), active, return_acts=True)
    assert out_1d.shape == (16,) and acts_1d.shape == (32,)

    out_3d, acts_3d = layer(torch.randn(3, 5, 16), active, return_acts=True)
    assert out_3d.shape == (3, 5, 16) and acts_3d.shape == (3, 5, 32)

    per_sample_mask = active.unsqueeze(0).expand(6, 32)
    out_per_sample = layer(z2, per_sample_mask)
    assert torch.allclose(out_after, out_per_sample, rtol=0.0, atol=0.0)

    # float64 forward + backward support.
    layer64 = MaskedFFNLayer(d_model=16, d_substrate=32, activation="gelu").double()
    layer64.trainable_mask.copy_(active)
    z64 = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
    out64, acts64 = layer64(z64, active.double(), return_acts=True)
    assert out64.dtype == torch.float64 and acts64.dtype == torch.float64
    out64.pow(2).sum().backward()
    assert layer64.W1.grad.dtype == torch.float64
    assert torch.all(layer64.W1.grad[:8] == 0.0)
    assert torch.all(layer64.W1.grad[20:] == 0.0)
    assert layer64.W1.grad[8:20].abs().sum().item() > 0.0


def test_masked_ffn_backward_hooks_dynamic_updates_and_skip_grad() -> None:
    torch.manual_seed(11)
    layer = MaskedFFNLayer(d_model=32, d_substrate=64, activation="gelu")
    z = torch.randn(8, 32, requires_grad=True)
    all_active = torch.ones(64)

    # Zero trainable_mask zeroes FFN grads while keeping z.grad non-zero via residual skip.
    layer.trainable_mask.zero_()
    layer(z, all_active).pow(2).sum().backward()
    assert torch.all(layer.W1.grad == 0.0)
    assert torch.all(layer.b1.grad == 0.0)
    assert torch.all(layer.W2.grad == 0.0)
    assert z.grad is not None and z.grad.abs().sum().item() > 0.0

    # Dynamic trainable_mask mutation immediately changes which slice gets gradients.
    layer.zero_grad(set_to_none=True)
    m1 = torch.zeros(64)
    m1[10:20] = 1.0
    layer.trainable_mask.copy_(m1)
    layer(z.detach(), all_active).pow(2).sum().backward()
    assert layer.W1.grad[10:20].abs().sum().item() > 0.0
    assert layer.b1.grad[10:20].abs().sum().item() > 0.0
    assert layer.W2.grad[:, 10:20].abs().sum().item() > 0.0
    assert torch.all(layer.W1.grad[:10] == 0.0) and torch.all(layer.W1.grad[20:] == 0.0)
    assert torch.all(layer.b1.grad[:10] == 0.0) and torch.all(layer.b1.grad[20:] == 0.0)
    assert torch.all(layer.W2.grad[:, :10] == 0.0) and torch.all(layer.W2.grad[:, 20:] == 0.0)

    layer.zero_grad(set_to_none=True)
    m2 = torch.zeros(64)
    m2[40:50] = 1.0
    layer.trainable_mask.copy_(m2)
    layer(z.detach(), all_active).pow(2).sum().backward()
    assert torch.all(layer.W1.grad[10:20] == 0.0)
    assert layer.W1.grad[40:50].abs().sum().item() > 0.0


def test_bhna_substrate_architecture_and_reserve_zero_gate_invariance() -> None:
    cfg = _load_base_config()
    torch.manual_seed(17)
    model = BHNASubstrate(cfg)

    assert isinstance(model.input_stem, nn.Linear)
    assert model.input_stem.in_features == CANONICAL_IN_DIM == 26
    assert model.input_stem.out_features == int(cfg["model"]["d_model"])
    assert len(model.layers) == int(cfg["model"]["num_layers"])
    assert all(isinstance(layer, MaskedFFNLayer) for layer in model.layers)
    assert isinstance(model.readout, nn.Linear)
    assert model.readout.in_features == int(cfg["model"]["d_model"])
    assert model.readout.out_features == 4

    assert model.V_FFN.W1.shape == (96, int(cfg["model"]["d_model"]))
    assert model.V_FFN.W2.shape == (int(cfg["model"]["d_model"]), 96)
    assert model.H_FFN.W1.shape == (32, int(cfg["model"]["d_model"]))
    assert model.H_FFN.W2.shape == (int(cfg["model"]["d_model"]), 32)
    assert all(not p.requires_grad for p in model.V_FFN.parameters())
    assert all(not p.requires_grad for p in model.H_FFN.parameters())
    assert float(model.alpha_V.item()) == 0.0 and not model.alpha_V.requires_grad
    assert float(model.alpha_H.item()) == 0.0 and not model.alpha_H.requires_grad

    # Invalid in_dim rejection in config and forward.
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["model"]["in_dim"] = 8
    with pytest.raises(ValueError):
        BHNASubstrate(bad_cfg)
    with pytest.raises(ValueError):
        model(torch.randn(4, 8))

    # Zero-gate invariance: perturbing reserve weights has zero effect on forward and zero grad.
    x_enc = torch.randn(10, 26)
    y_before, acts = model(x_enc, mask=None, return_acts=True)
    assert y_before.shape == (10, 4)
    assert len(acts) == len(model.layers)
    ga_end = cfg["slices"]["general_active"][1]
    for layer_acts in acts:
        assert layer_acts.shape == (10, int(cfg["model"]["d_substrate"]))
        assert torch.all(layer_acts[:, ga_end:] == 0.0)

    with torch.no_grad():
        for p in model.V_FFN.parameters():
            p.add_(12.5)
        for p in model.H_FFN.parameters():
            p.add_(-7.5)
    y_after = model(x_enc)
    assert torch.allclose(y_before, y_after, rtol=0.0, atol=0.0)

    y_after.pow(2).sum().backward()
    for p in list(model.V_FFN.parameters()) + list(model.H_FFN.parameters()):
        assert p.grad is None

    # Non-zero alpha_V engages V_FFN output and param/FLOP accounting.
    base_params, total_params = model.count_params(model.get_general_mask())
    base_flops = model.count_active_flops(model.get_general_mask())
    with torch.no_grad():
        model.alpha_V.fill_(1.0)
    y_with_v = model(x_enc)
    assert not torch.allclose(y_before, y_with_v, rtol=0.0, atol=0.0)
    v_params, total_params_2 = model.count_params(model.get_general_mask())
    v_flops = model.count_active_flops(model.get_general_mask())
    assert total_params == total_params_2
    assert v_params > base_params
    assert v_flops > base_flops


def test_autoregressive_depth3_and_slice_mask_helpers() -> None:
    cfg = _load_base_config()
    torch.manual_seed(23)
    model = BHNASubstrate(cfg)
    model.eval()
    mask = model.get_general_mask()

    # Slice mask bounds validation.
    empty = model.get_slice_mask(10, 10)
    assert torch.all(empty == 0.0)
    for bad_s, bad_e in ((-1, 10), (0, 513), (20, 10)):
        with pytest.raises(ValueError):
            model.get_slice_mask(bad_s, bad_e)
    with pytest.raises(ValueError):
        model.set_trainable_mask(torch.ones(511))

    # Batched tensor op IDs.
    bsz = 8
    x = torch.randn(bsz, 4)
    op1 = torch.randint(0, 6, (bsz,))
    op2 = torch.randint(0, 6, (bsz,))
    op3 = torch.randint(0, 6, (bsz,))
    p1 = torch.randn(bsz, 4)
    p2 = torch.randn(bsz, 4)
    p3 = torch.randn(bsz, 4)

    y_auto = model.forward_autoregressive_depth3(x, op1, p1, op2, p2, op3, p3, mask=mask)
    enc1 = _local_encode_26d(x, op1, p1, op2, p2)
    x_mid = model(enc1, mask=mask)
    enc2 = _local_encode_26d(
        x_mid,
        op3,
        p3,
        torch.full((bsz,), NONE_OP, dtype=torch.long),
        torch.zeros_like(p3),
    )
    y_explicit = model(enc2, mask=mask)
    assert y_auto.shape == (bsz, 4)
    assert torch.allclose(y_auto, y_explicit, rtol=0.0, atol=0.0)

    # Scalar op IDs with batched inputs.
    y_scalar_ops = model.forward_autoregressive_depth3(x, 0, p1, 1, p2, 2, p3, mask=mask)
    assert y_scalar_ops.shape == (bsz, 4)
    assert torch.isfinite(y_scalar_ops).all()

    # Unbatched (4,) input with scalar op IDs, plus backward differentiability.
    x_single = torch.randn(4, requires_grad=True)
    y_single = model.forward_autoregressive_depth3(
        x_single, 0, torch.randn(4), 2, torch.randn(4), 4, torch.randn(4), mask=mask
    )
    assert y_single.shape == (4,)
    y_single.pow(2).sum().backward()
    assert x_single.grad is not None and x_single.grad.abs().sum().item() > 0.0
    assert model.layers[0].W1.grad[:160].abs().sum().item() > 0.0


def test_count_params_and_flops_accuracy_and_proportional_expansion() -> None:
    cfg_160 = _load_base_config()
    cfg_256 = _make_calibrated_config(general_end=256)

    m_160 = BHNASubstrate(cfg_160)
    m_256 = BHNASubstrate(cfg_256)

    g_160 = m_160.get_general_mask()
    g_256 = m_256.get_general_mask()
    zero_160 = torch.zeros(512)
    full_160 = torch.ones(512)

    p_z, tot_160 = m_160.count_params(zero_160)
    p_g160, tot_160_b = m_160.count_params(g_160)
    p_full, tot_160_c = m_160.count_params(full_160)
    assert tot_160 == tot_160_b == tot_160_c == sum(p.numel() for p in m_160.parameters())
    assert 0 < p_z < p_g160 < p_full <= tot_160

    # Exact closed-form checks (d_model=64, num_layers=2, in_dim=26, readout=4).
    d_model = 64
    num_layers = 2
    base_params = (26 * d_model + d_model) + num_layers * (2 * d_model) + (d_model * 4 + 4)
    assert p_z == base_params
    assert p_g160 == base_params + num_layers * 160 * (2 * d_model + 1)
    assert p_full == base_params + num_layers * 512 * (2 * d_model + 1)

    p_g256, tot_256 = m_256.count_params(g_256)
    assert tot_256 > tot_160
    assert p_g256 == base_params + num_layers * 256 * (2 * d_model + 1)
    # Per-neuron marginal active param count is identical regardless of tail size.
    assert (p_g256 - p_g160) == num_layers * (256 - 160) * (2 * d_model + 1)

    # Exact 2 * active_MACs FLOP checks and proportionality.
    f_z = m_160.count_active_flops(zero_160)
    f_g160 = m_160.count_active_flops(g_160)
    f_g256 = m_256.count_active_flops(g_256)
    f_full = m_160.count_active_flops(full_160)
    base_flops = 2 * (26 * d_model + d_model * 4)
    assert f_z == base_flops
    assert f_g160 == base_flops + num_layers * (4 * 160 * d_model)
    assert f_g256 == base_flops + num_layers * (4 * 256 * d_model)
    assert f_full == base_flops + num_layers * (4 * 512 * d_model)
    assert 0 < f_z < f_g160 < f_g256 < f_full


def test_freeze_phase1_idempotency_and_readout_option() -> None:
    cfg = _load_base_config()
    model = BHNASubstrate(cfg)
    ga_end = cfg["slices"]["general_active"][1]

    model.freeze_phase1()
    snap_masks_1 = [layer.trainable_mask.clone() for layer in model.layers]
    model.freeze_phase1()
    snap_masks_2 = [layer.trainable_mask.clone() for layer in model.layers]

    for p in model.input_stem.parameters():
        assert not p.requires_grad
    for p in model.readout.parameters():
        assert not p.requires_grad
    for p in list(model.V_FFN.parameters()) + list(model.H_FFN.parameters()):
        assert not p.requires_grad
    assert not model.alpha_V.requires_grad and not model.alpha_H.requires_grad
    for layer, m1, m2 in zip(model.layers, snap_masks_1, snap_masks_2):
        assert torch.equal(m1, m2)
        assert torch.all(m2[:ga_end] == 0.0)
        assert torch.all(m2[ga_end:] == 1.0)
        for p in layer.norm.parameters():
            assert not p.requires_grad

    model_open_readout = BHNASubstrate(cfg)
    model_open_readout.freeze_phase1(freeze_readout=False)
    assert all(p.requires_grad for p in model_open_readout.readout.parameters())
    assert all(not p.requires_grad for p in model_open_readout.input_stem.parameters())


@pytest.mark.parametrize(
    ("general_end", "d_substrate", "s_start", "s_end"),
    [
        (160, 512, 160, 200),
        (256, 608, 256, 296),
    ],
)
def test_phase3_5step_adamw_parameter_safety(
    general_end: int,
    d_substrate: int,
    s_start: int,
    s_end: int,
) -> None:
    """Mandatory Phase 3 test: 5 fresh AdamW(weight_decay=0.0) steps update only specialist slice."""
    cfg = _load_base_config() if general_end == 160 else _make_calibrated_config(general_end)
    assert cfg["model"]["d_substrate"] == d_substrate
    assert cfg["slices"]["S1_priv"] == [s_start, s_end]

    torch.manual_seed(42 + general_end)
    model = BHNASubstrate(cfg)
    model.freeze_phase1()
    s1_mask = model.get_slice_mask(s_start, s_end)
    model.set_trainable_mask(s1_mask)

    snap = {
        "W1": [layer.W1.detach().clone() for layer in model.layers],
        "b1": [layer.b1.detach().clone() for layer in model.layers],
        "W2": [layer.W2.detach().clone() for layer in model.layers],
        "stem_w": model.input_stem.weight.detach().clone(),
        "stem_b": model.input_stem.bias.detach().clone(),
        "norms": [
            (layer.norm.weight.detach().clone(), layer.norm.bias.detach().clone())
            for layer in model.layers
        ],
        "readout_w": model.readout.weight.detach().clone(),
        "readout_b": model.readout.bias.detach().clone(),
        "V_FFN": [p.detach().clone() for p in model.V_FFN.parameters()],
        "H_FFN": [p.detach().clone() for p in model.H_FFN.parameters()],
        "alpha_V": model.alpha_V.detach().clone(),
        "alpha_H": model.alpha_H.detach().clone(),
    }

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-2,
        weight_decay=0.0,
    )
    active_eval_mask = (model.get_general_mask() + s1_mask).clamp(max=1.0)

    for _ in range(5):
        x = torch.randn(32, 4)
        op1 = torch.zeros(32, dtype=torch.long)
        p1 = torch.randn(32, 4)
        op2 = torch.full((32,), NONE_OP, dtype=torch.long)
        p2 = torch.zeros(32, 4)
        x_enc = _local_encode_26d(x, op1, p1, op2, p2)
        target = torch.randn(32, 4)

        optimizer.zero_grad()
        pred = model(x_enc, mask=active_eval_mask)
        loss = torch.mean((pred - target) ** 2)
        loss.backward()
        optimizer.step()

    # Frozen components must remain bit-identical.
    assert torch.allclose(model.input_stem.weight, snap["stem_w"], rtol=0.0, atol=0.0)
    assert torch.allclose(model.input_stem.bias, snap["stem_b"], rtol=0.0, atol=0.0)
    assert torch.allclose(model.readout.weight, snap["readout_w"], rtol=0.0, atol=0.0)
    assert torch.allclose(model.readout.bias, snap["readout_b"], rtol=0.0, atol=0.0)

    for p_now, p_old in zip(model.V_FFN.parameters(), snap["V_FFN"]):
        assert torch.allclose(p_now, p_old, rtol=0.0, atol=0.0)
    for p_now, p_old in zip(model.H_FFN.parameters(), snap["H_FFN"]):
        assert torch.allclose(p_now, p_old, rtol=0.0, atol=0.0)
    assert torch.allclose(model.alpha_V, snap["alpha_V"], rtol=0.0, atol=0.0)
    assert torch.allclose(model.alpha_H, snap["alpha_H"], rtol=0.0, atol=0.0)

    for i, layer in enumerate(model.layers):
        nw, nb = snap["norms"][i]
        assert torch.allclose(layer.norm.weight, nw, rtol=0.0, atol=0.0)
        assert torch.allclose(layer.norm.bias, nb, rtol=0.0, atol=0.0)

        # 0:general_end bit-identical.
        assert torch.allclose(layer.W1[:general_end], snap["W1"][i][:general_end], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.b1[:general_end], snap["b1"][i][:general_end], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.W2[:, :general_end], snap["W2"][i][:, :general_end], rtol=0.0, atol=0.0)

        # Inactive slots bit-identical.
        assert torch.allclose(layer.W1[s_end:], snap["W1"][i][s_end:], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.b1[s_end:], snap["b1"][i][s_end:], rtol=0.0, atol=0.0)
        assert torch.allclose(layer.W2[:, s_end:], snap["W2"][i][:, s_end:], rtol=0.0, atol=0.0)

        # Specialist slice S1 MUST actually update.
        assert not torch.allclose(layer.W1[s_start:s_end], snap["W1"][i][s_start:s_end], rtol=0.0, atol=0.0)
        assert not torch.allclose(layer.b1[s_start:s_end], snap["b1"][i][s_start:s_end], rtol=0.0, atol=0.0)
        assert not torch.allclose(layer.W2[:, s_start:s_end], snap["W2"][i][:, s_start:s_end], rtol=0.0, atol=0.0)


def test_phase3_negative_controls_nonzero_weight_decay_and_stale_momentum() -> None:
    cfg = _load_base_config()
    torch.manual_seed(99)
    model = BHNASubstrate(cfg)
    model.freeze_phase1()
    model.set_trainable_mask(model.get_slice_mask(160, 200))
    w1_before = model.layers[0].W1[:160].detach().clone()

    opt_bad = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-2,
        weight_decay=0.1,
    )
    opt_bad.zero_grad()
    model(torch.randn(8, 26), mask=model.get_general_mask()).pow(2).sum().backward()
    opt_bad.step()
    assert not torch.allclose(model.layers[0].W1[:160], w1_before, rtol=0.0, atol=0.0)

    # Stale Phase 1 optimizer carrying non-zero momentum also drifts frozen weights.
    model2 = BHNASubstrate(cfg)
    gen_mask = model2.get_general_mask()
    model2.set_trainable_mask(gen_mask)
    stale_opt = torch.optim.AdamW(
        [p for p in model2.parameters() if p.requires_grad],
        lr=1e-2,
        weight_decay=0.0,
    )
    for _ in range(2):
        stale_opt.zero_grad()
        model2(torch.randn(8, 26), mask=gen_mask).pow(2).sum().backward()
        stale_opt.step()

    model2.freeze_phase1()
    model2.set_trainable_mask(model2.get_slice_mask(160, 200))
    w1_before2 = model2.layers[0].W1[:160].detach().clone()
    stale_opt.zero_grad()
    model2(torch.randn(8, 26), mask=model2.get_slice_mask(0, 200)).pow(2).sum().backward()
    stale_opt.step()
    assert not torch.allclose(model2.layers[0].W1[:160], w1_before2, rtol=0.0, atol=0.0)
