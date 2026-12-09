"""Opaque-box helper functions for BHNA v1.1 E2E tests.

Top-level imports are strictly Python stdlib; third-party modules are imported lazily.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_yaml_config(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config {path}, got {type(data).__name__}")
    return data


def extract_state_dict(ckpt_payload: Any) -> dict[str, Any]:
    import torch

    if isinstance(ckpt_payload, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt_payload and isinstance(ckpt_payload[key], dict):
                return ckpt_payload[key]
        if ckpt_payload and all(isinstance(v, torch.Tensor) for v in ckpt_payload.values()):
            return ckpt_payload
    raise KeyError("Could not locate a valid tensor state_dict in checkpoint payload")


def compute_mse(y_pred: Any, y_true: Any) -> float:
    import torch

    pred = y_pred.detach().to(dtype=torch.float64)
    target = y_true.detach().to(dtype=torch.float64)
    return float(torch.mean((pred - target) ** 2).item())


def compute_r2(y_pred: Any, y_true: Any) -> float:
    import torch

    pred = y_pred.detach().to(dtype=torch.float64)
    target = y_true.detach().to(dtype=torch.float64)
    ss_res = torch.sum((target - pred) ** 2)
    mean_target = torch.mean(target, dim=0, keepdim=True)
    ss_tot = torch.sum((target - mean_target) ** 2)
    if float(ss_tot.item()) == 0.0:
        return 1.0 if float(ss_res.item()) == 0.0 else 0.0
    return float((1.0 - ss_res / ss_tot).item())


def slice_bounds(cfg: dict[str, Any]) -> dict[str, tuple[int, int]]:
    slices = cfg["slices"]
    names = (
        "U",
        "G1",
        "G2",
        "general_active",
        "S1_priv",
        "S2_priv",
        "S3_priv",
        "S4_priv",
        "S5_priv",
        "S6_priv",
        "D_lin_priv",
        "D_vec_priv",
    )
    return {name: (int(slices[name][0]), int(slices[name][1])) for name in names}


def general_end(cfg: dict[str, Any]) -> int:
    start, end = slice_bounds(cfg)["general_active"]
    assert start == 0
    return end


def load_strict_json(path: Path) -> dict[str, Any]:
    def _reject_const(token: str) -> None:
        raise ValueError(f"Invalid non-standard JSON constant {token!r} in {path}")

    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh, parse_constant=_reject_const)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def validate_budget_and_slices(cfg: dict[str, Any]) -> None:
    required_roots = {
        "experiment_id",
        "seeds",
        "model",
        "slices",
        "data",
        "training",
        "gates",
        "freeze_schedule",
    }
    missing = required_roots - set(cfg.keys())
    if missing:
        raise KeyError(f"Missing required root keys in config: {sorted(missing)}")

    model = cfg["model"]
    if int(model["in_dim"]) != 26:
        raise ValueError(f"model.in_dim must be locked at 26, got {model['in_dim']}")
    if int(model["d_model"]) < 64:
        raise ValueError(f"model.d_model must be >= 64, got {model['d_model']}")
    if int(model["num_layers"]) < 2:
        raise ValueError(f"model.num_layers must be >= 2, got {model['num_layers']}")

    v_ffn = int(model["V_FFN"])
    h_ffn = int(model["H_FFN"])
    reserve_units = int(model["reserve_units"])
    d_substrate = int(model["d_substrate"])
    total_budget = int(model["total_neuron_budget"])
    if v_ffn != 96 or h_ffn != 32 or reserve_units != 128:
        raise ValueError("Reserve unit budget must be V_FFN=96, H_FFN=32, reserve_units=128")
    if float(model["alpha_V"]) != 0.0 or float(model["alpha_H"]) != 0.0:
        raise ValueError("Phase 1 reserve gates alpha_V and alpha_H must be 0.0")
    if total_budget != d_substrate + reserve_units:
        raise ValueError(
            f"total_neuron_budget ({total_budget}) != d_substrate ({d_substrate}) + {reserve_units}"
        )

    bounds = slice_bounds(cfg)
    u_s, u_e = bounds["U"]
    g1_s, g1_e = bounds["G1"]
    g2_s, g2_e = bounds["G2"]
    ga_s, ga_e = bounds["general_active"]
    if not (u_s == 0 and u_s < u_e == g1_s < g1_e == g2_s < g2_e == ga_e and ga_s == 0):
        raise ValueError("General/Universal slices U, G1, G2 must be contiguous from 0 to general_active[1]")

    general_width = ga_e - ga_s
    expected_d_sub = general_width + 240 + 112
    if d_substrate != expected_d_sub:
        raise ValueError(
            f"Proportional expansion violated: d_substrate={d_substrate}, expected {expected_d_sub}"
        )

    cursor = ga_e
    for idx in range(1, 7):
        s_start, s_end = bounds[f"S{idx}_priv"]
        if s_start != cursor or (s_end - s_start) != 40:
            raise ValueError(f"S{idx}_priv={[s_start, s_end]} not contiguous 40u starting at {cursor}")
        cursor = s_end

    dl_s, dl_e = bounds["D_lin_priv"]
    dv_s, dv_e = bounds["D_vec_priv"]
    if dl_s != cursor or (dl_e - dl_s) != 56:
        raise ValueError(f"D_lin_priv={[dl_s, dl_e]} must be 56u starting at {cursor}")
    if dv_s != dl_e or (dv_e - dv_s) != 56:
        raise ValueError(f"D_vec_priv={[dv_s, dv_e]} must be 56u starting at {dl_e}")
    if dv_e != d_substrate:
        raise ValueError(f"Final core slice end {dv_e} != d_substrate {d_substrate}")
