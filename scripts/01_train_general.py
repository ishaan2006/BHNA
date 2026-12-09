"""Phase 1 General Cloud 5-seed training, autoregressive depth-3 evaluation, and R4 gate calibration."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bhna.data import compute_r2, make_dataloaders, verify_no_algebraic_leakage
from bhna.substrate import BHNASubstrate

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "bhna_v1.yaml"
FIXED_TAIL_UNITS = 352  # 6 * 40 (S1..S6) + 56 (D_lin) + 56 (D_vec)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return copy.deepcopy(yaml.safe_load(f))


def save_config(cfg: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def resolve_output_dirs(
    config_path: Path,
    cfg: dict[str, Any],
    output_dir: Path | None = None,
    checkpoint_dir: Path | None = None,
    results_dir: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Resolve base_dir, checkpoint_dir, and results_dir cleanly without touching repo dirs in isolated runs."""
    cfg_resolved = config_path.resolve()
    if output_dir is not None:
        base_dir = output_dir.resolve()
        ckpt_dir = (
            checkpoint_dir.resolve()
            if checkpoint_dir is not None
            else base_dir / "checkpoints"
        )
        res_dir = (
            results_dir.resolve()
            if results_dir is not None
            else base_dir / "results"
        )
        return base_dir, ckpt_dir, res_dir

    base_dir = (
        cfg_resolved.parent.parent
        if cfg_resolved.parent.name == "configs"
        else cfg_resolved.parent
    )

    if checkpoint_dir is not None:
        ckpt_dir = checkpoint_dir.resolve()
    else:
        raw_ckpt = Path(cfg.get("training", {}).get("checkpoint_dir", "checkpoints"))
        ckpt_dir = raw_ckpt if raw_ckpt.is_absolute() else (base_dir / raw_ckpt)

    if results_dir is not None:
        res_dir = results_dir.resolve()
    else:
        raw_res = Path(cfg.get("training", {}).get("results_dir", "results"))
        res_dir = raw_res if raw_res.is_absolute() else (base_dir / raw_res)

    return base_dir, ckpt_dir, res_dir


def recompute_proportional_slices(cfg: dict[str, Any], new_general_width: int) -> dict[str, Any]:
    """Expand general_active width while preserving contiguous disjoint slices and d_substrate = general_width + 352."""
    width = int(new_general_width)
    if width < 160:
        raise ValueError(f"new_general_width must be >= 160, got {width}")

    out = copy.deepcopy(cfg)
    model_cfg = out["model"]
    slices_cfg = out["slices"]

    # Preserve approximate 64:48:48 (40%:30%:30%) ratio across U, G1, G2.
    u_w = max(1, round(width * 64 / 160))
    g1_w = max(1, round(width * 48 / 160))
    g2_w = width - u_w - g1_w
    if g2_w <= 0:
        raise ValueError(f"Invalid split for general width {width}: {(u_w, g1_w, g2_w)}")

    slices_cfg["U"] = [0, u_w]
    slices_cfg["G1"] = [u_w, u_w + g1_w]
    slices_cfg["G2"] = [u_w + g1_w, width]
    slices_cfg["general_active"] = [0, width]

    for k in range(1, 7):
        start = width + (k - 1) * 40
        slices_cfg[f"S{k}_priv"] = [start, start + 40]

    d_lin_start = width + 240
    d_vec_start = width + 296
    slices_cfg["D_lin_priv"] = [d_lin_start, d_lin_start + 56]
    slices_cfg["D_vec_priv"] = [d_vec_start, d_vec_start + 56]
    slices_cfg["proportional_expansion_fixed_tail"] = FIXED_TAIL_UNITS

    d_substrate = width + FIXED_TAIL_UNITS
    reserve_units = int(model_cfg.get("reserve_units", 128))
    model_cfg["d_substrate"] = d_substrate
    model_cfg["total_neuron_budget"] = d_substrate + reserve_units
    return out


def _validate_guardrails(cfg: dict[str, Any]) -> None:
    gates_cfg = cfg.get("gates", {})
    if bool(gates_cfg.get("allow_l2_normalize", False)):
        raise ValueError("R4 guardrail violation: allow_l2_normalize must be False in Phase 1")
    if bool(gates_cfg.get("allow_seventh_op", False)):
        raise ValueError("R4 guardrail violation: allow_seventh_op must be False in Phase 1")
    ops = list(cfg.get("data", {}).get("ops", []))
    if len(ops) != 6 or any("l2" in op.lower() for op in ops):
        raise ValueError(f"R4 guardrail violation on data.ops: {ops}")
    wd = float(cfg.get("training", {}).get("weight_decay", 0.0))
    if wd != 0.0:
        raise ValueError(f"Phase 1 requires training.weight_decay == 0.0, got {wd}")


def evaluate_split(
    model: BHNASubstrate,
    loader: Any,
    general_mask: torch.Tensor,
    device: torch.device,
    is_depth3: bool = False,
) -> tuple[float, float]:
    """Evaluate MSE and global R^2 over concatenated full-split predictions and targets."""
    model.eval()
    ys: list[torch.Tensor] = []
    y_hats: list[torch.Tensor] = []

    with torch.no_grad():
        if is_depth3:
            for x, op1, p1, op2, p2, op3, p3, y in loader:
                pred = model.forward_autoregressive_depth3(
                    x.to(device),
                    op1.to(device),
                    p1.to(device),
                    op2.to(device),
                    p2.to(device),
                    op3.to(device),
                    p3.to(device),
                    mask=general_mask,
                )
                ys.append(y.detach().cpu())
                y_hats.append(pred.detach().cpu())
        else:
            for x_enc, y in loader:
                pred = model(x_enc.to(device), mask=general_mask)
                ys.append(y.detach().cpu())
                y_hats.append(pred.detach().cpu())

    y_all = torch.cat(ys, dim=0)
    y_hat_all = torch.cat(y_hats, dim=0)
    mse = float(((y_all - y_hat_all) ** 2).mean().item())
    r2 = float(compute_r2(y_all, y_hat_all))
    return r2, mse


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(values) > 1 else 0.0
    return mean, std


def evaluate_gate(records: list[dict[str, Any]], gates_cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute 5-seed mean ± std metrics and check against Phase 1 R4 thresholds."""
    metric_keys = (
        "atomic_r2",
        "atomic_mse",
        "familiar_r2",
        "familiar_mse",
        "heldout_r2",
        "heldout_mse",
        "depth3_r2",
        "depth3_mse",
    )
    aggregate: dict[str, float | int] = {}
    for key in metric_keys:
        mean, std = _mean_std([float(r[key]) for r in records])
        aggregate[f"{key}_mean"] = mean
        aggregate[f"{key}_std"] = std

    aggregate["active_params"] = int(records[0]["active_params"])
    aggregate["total_params"] = int(records[0]["total_params"])
    aggregate["active_flops"] = int(records[0]["active_flops"])

    atomic_r2_min = float(gates_cfg.get("atomic_r2_min", 0.98))
    atomic_mse_max = float(gates_cfg.get("atomic_mse_max", 0.02))
    familiar_r2_min = float(gates_cfg.get("familiar_r2_min", 0.95))
    familiar_mse_max = float(gates_cfg.get("familiar_mse_max", 0.05))
    heldout_r2_max = float(gates_cfg.get("heldout_r2_max", 0.65))

    atomic_r2_ok = aggregate["atomic_r2_mean"] >= atomic_r2_min
    atomic_mse_ok = aggregate["atomic_mse_mean"] <= atomic_mse_max
    familiar_r2_ok = aggregate["familiar_r2_mean"] >= familiar_r2_min
    familiar_mse_ok = aggregate["familiar_mse_mean"] <= familiar_mse_max
    heldout_r2_ok = aggregate["heldout_r2_mean"] <= heldout_r2_max

    underfit = not (atomic_r2_ok and atomic_mse_ok and familiar_r2_ok and familiar_mse_ok)
    heldout_too_high = not heldout_r2_ok
    gate_passed = (not underfit) and (not heldout_too_high)

    return {
        "gate_passed": gate_passed,
        "underfit": underfit,
        "heldout_too_high": heldout_too_high,
        "checks": {
            "atomic_r2_ok": atomic_r2_ok,
            "atomic_mse_ok": atomic_mse_ok,
            "familiar_r2_ok": familiar_r2_ok,
            "familiar_mse_ok": familiar_mse_ok,
            "heldout_r2_ok": heldout_r2_ok,
        },
        "aggregate": aggregate,
    }


def apply_calibration_step(
    cfg: dict[str, Any],
    gate_eval: dict[str, Any],
    underfit_step: int,
    verify_leakage: bool = True,
) -> tuple[dict[str, Any], list[str], int, bool]:
    """Apply one R4 calibration adjustment step without ever adding L2 normalize or a 7th op."""
    new_cfg = copy.deepcopy(cfg)
    _validate_guardrails(new_cfg)
    actions: list[str] = []
    changed = False

    if gate_eval["heldout_too_high"]:
        fam_offsets = list(new_cfg["data"]["familiar_offsets"])
        if fam_offsets == [1, 2, 3]:
            new_cfg["data"]["familiar_offsets"] = [1, 2]
            new_cfg["data"]["heldout_offsets"] = [3, 4, 5]
            actions.append("shrink familiar_offsets [1,2,3] -> [1,2]")
            changed = True
        elif fam_offsets == [1, 2]:
            new_cfg["data"]["familiar_offsets"] = [1]
            new_cfg["data"]["heldout_offsets"] = [2, 3, 4, 5]
            actions.append("shrink familiar_offsets [1,2] -> [1]")
            changed = True
        else:
            actions.append(f"familiar_offsets already minimal ({fam_offsets}); cannot shrink further")

        if changed and verify_leakage:
            verify_no_algebraic_leakage(
                familiar_offsets=tuple(new_cfg["data"]["familiar_offsets"]),
                raise_on_leak=True,
            )
            actions.append("verified zero algebraic leakage on shrunk offsets")

    next_underfit_step = underfit_step
    if gate_eval["underfit"]:
        if underfit_step == 0:
            new_d_model = max(int(new_cfg["model"]["d_model"]), 96)
            new_epochs = max(int(new_cfg["training"]["epochs"]), 60)
            if (
                new_d_model != int(new_cfg["model"]["d_model"])
                or new_epochs != int(new_cfg["training"]["epochs"])
            ):
                new_cfg["model"]["d_model"] = new_d_model
                new_cfg["training"]["epochs"] = new_epochs
                actions.append(f"underfit step 1: d_model={new_d_model}, epochs={new_epochs}")
                changed = True
            next_underfit_step = 1
        elif underfit_step == 1:
            ga_start, ga_end = new_cfg["slices"]["general_active"]
            cur_width = int(ga_end) - int(ga_start)
            new_width = max(cur_width, 256)
            new_layers = max(int(new_cfg["model"]["num_layers"]), 3)
            if new_width != cur_width:
                new_cfg = recompute_proportional_slices(new_cfg, new_width)
                changed = True
            if new_layers != int(new_cfg["model"]["num_layers"]):
                new_cfg["model"]["num_layers"] = new_layers
                changed = True
            actions.append(
                f"underfit step 2: general_active=[0, {new_width}], "
                f"d_substrate={new_cfg['model']['d_substrate']}, num_layers={new_layers}"
            )
            next_underfit_step = 2
        elif underfit_step == 2:
            new_d_model = max(int(new_cfg["model"]["d_model"]), 128)
            new_epochs = max(int(new_cfg["training"]["epochs"]), 80)
            if (
                new_d_model != int(new_cfg["model"]["d_model"])
                or new_epochs != int(new_cfg["training"]["epochs"])
            ):
                new_cfg["model"]["d_model"] = new_d_model
                new_cfg["training"]["epochs"] = new_epochs
                actions.append(f"underfit step 3: d_model={new_d_model}, epochs={new_epochs}")
                changed = True
            next_underfit_step = 3
        else:
            actions.append("underfit capacity schedule exhausted")

    return new_cfg, actions, next_underfit_step, changed


def train_and_eval_seed(
    seed: int,
    cfg: dict[str, Any],
    ckpt_dir: Path,
    base_dir: Path,
    calibration_round: int,
) -> dict[str, Any]:
    """Train BHNASubstrate general slice for one seed, evaluate all splits + depth3, freeze Phase 1, save ckpt."""
    _validate_guardrails(cfg)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    loaders = make_dataloaders(seed, cfg)
    device = torch.device(str(cfg["training"].get("device", "cpu")))

    model = BHNASubstrate(cfg).to(device)
    general_mask = model.get_general_mask(device=device, dtype=torch.float32)
    model.set_trainable_mask(general_mask)

    lr = float(cfg["training"]["lr"])
    epochs = int(cfg["training"]["epochs"])
    eta_min = float(cfg["training"].get("eta_min", 0.0))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.0,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(epochs, 1),
        eta_min=eta_min,
    )

    for _epoch in range(epochs):
        model.train()
        for x_enc, y in loaders["train_mixed"]:
            x_enc_dev = x_enc.to(device)
            y_dev = y.to(device)
            optimizer.zero_grad()
            y_hat = model(x_enc_dev, mask=general_mask)
            loss = F.mse_loss(y_hat, y_dev)
            loss.backward()
            optimizer.step()
        scheduler.step()

    atomic_r2, atomic_mse = evaluate_split(
        model, loaders["atomic"], general_mask, device, is_depth3=False
    )
    familiar_r2, familiar_mse = evaluate_split(
        model, loaders["familiar"], general_mask, device, is_depth3=False
    )
    heldout_r2, heldout_mse = evaluate_split(
        model, loaders["heldout"], general_mask, device, is_depth3=False
    )
    depth3_r2, depth3_mse = evaluate_split(
        model, loaders["depth3"], general_mask, device, is_depth3=True
    )

    active_params, total_params = model.count_params(general_mask)
    active_flops = model.count_active_flops(general_mask)

    model.freeze_phase1()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"phase1_general_seed{seed}.pt"

    metrics_dict = {
        "atomic_r2": atomic_r2,
        "atomic_mse": atomic_mse,
        "familiar_r2": familiar_r2,
        "familiar_mse": familiar_mse,
        "heldout_r2": heldout_r2,
        "heldout_mse": heldout_mse,
        "depth3_r2": depth3_r2,
        "depth3_mse": depth3_mse,
    }

    cpu_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ckpt_payload = {
        "experiment_id": cfg["experiment_id"],
        "phase": 1,
        "seed": int(seed),
        "calibration_round": int(calibration_round),
        "model_state_dict": cpu_state_dict,
        "config": copy.deepcopy(cfg),
        "general_mask": general_mask.detach().cpu().clone(),
        "frozen_phase1": True,
        "active_params": int(active_params),
        "total_params": int(total_params),
        "active_flops": int(active_flops),
        "metrics": metrics_dict,
    }
    torch.save(ckpt_payload, ckpt_path)

    ckpt_rel = (
        ckpt_path.relative_to(base_dir).as_posix()
        if ckpt_path.is_relative_to(base_dir)
        else str(ckpt_path)
    )

    return {
        "experiment_id": cfg["experiment_id"],
        "seed": int(seed),
        "active_params": int(active_params),
        "total_params": int(total_params),
        "active_flops": int(active_flops),
        "atomic_r2": float(atomic_r2),
        "familiar_r2": float(familiar_r2),
        "heldout_r2": float(heldout_r2),
        "depth3_r2": float(depth3_r2),
        "mean_iia": None,
        "checkpoint_path": ckpt_rel,
        "atomic_mse": float(atomic_mse),
        "familiar_mse": float(familiar_mse),
        "heldout_mse": float(heldout_mse),
        "depth3_mse": float(depth3_mse),
        "calibration_round": int(calibration_round),
        "gate_passed": False,
    }


def _write_round_outputs(
    res_dir: Path,
    cfg: dict[str, Any],
    seeds: list[int],
    records: list[dict[str, Any]],
    gate_eval: dict[str, Any],
    calibration_round: int,
    calibration_history: list[dict[str, Any]],
) -> dict[str, Any]:
    res_dir.mkdir(parents=True, exist_ok=True)
    gate_passed = bool(gate_eval["gate_passed"])

    for rec in records:
        rec["gate_passed"] = gate_passed
        rec_path = res_dir / f"phase1_general_seed{rec['seed']}.json"
        with rec_path.open("w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)
            f.write("\n")

    summary = {
        "experiment_id": cfg["experiment_id"],
        "seeds": list(seeds),
        "calibration_round": int(calibration_round),
        "gate_passed": gate_passed,
        "gate_thresholds": copy.deepcopy(cfg["gates"]),
        "gate_checks": copy.deepcopy(gate_eval["checks"]),
        "aggregate": copy.deepcopy(gate_eval["aggregate"]),
        "calibration_history": copy.deepcopy(calibration_history),
        "per_seed": copy.deepcopy(records),
        "config": copy.deepcopy(cfg),
    }
    summary_path = res_dir / "phase1_general_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    return summary


def run_phase1(
    cfg: dict[str, Any],
    config_path: Path,
    output_dir: Path | None = None,
    checkpoint_dir: Path | None = None,
    results_dir: Path | None = None,
    seeds_override: list[int] | None = None,
    epochs_override: int | None = None,
    device_override: str | None = None,
    max_calibration_rounds_override: int | None = None,
    no_calibrate: bool = False,
) -> dict[str, Any]:
    """Execute 5-seed Phase 1 training, R4 gate evaluation, and bounded auto-calibration."""
    working_cfg = copy.deepcopy(cfg)
    if epochs_override is not None:
        if epochs_override <= 0:
            raise ValueError(f"--epochs must be positive, got {epochs_override}")
        working_cfg["training"]["epochs"] = int(epochs_override)
    if device_override is not None:
        working_cfg["training"]["device"] = str(device_override)

    _validate_guardrails(working_cfg)

    seeds = [int(s) for s in (seeds_override if seeds_override is not None else working_cfg["seeds"])]
    max_rounds = int(
        max_calibration_rounds_override
        if max_calibration_rounds_override is not None
        else working_cfg.get("gates", {}).get("max_calibration_rounds", 3)
    )
    if no_calibrate:
        max_rounds = 0

    base_dir, ckpt_dir, res_dir = resolve_output_dirs(
        config_path=config_path,
        cfg=working_cfg,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        results_dir=results_dir,
    )

    isolated = output_dir is not None
    calibration_history: list[dict[str, Any]] = []
    underfit_step = 0
    round_idx = 0

    while True:
        print(
            f"[Phase 1 | Round {round_idx}] seeds={seeds} "
            f"d_model={working_cfg['model']['d_model']} "
            f"num_layers={working_cfg['model']['num_layers']} "
            f"d_substrate={working_cfg['model']['d_substrate']} "
            f"general_active={working_cfg['slices']['general_active']} "
            f"familiar_offsets={working_cfg['data']['familiar_offsets']} "
            f"epochs={working_cfg['training']['epochs']}"
        )

        records: list[dict[str, Any]] = []
        for seed in seeds:
            rec = train_and_eval_seed(
                seed=seed,
                cfg=working_cfg,
                ckpt_dir=ckpt_dir,
                base_dir=base_dir,
                calibration_round=round_idx,
            )
            records.append(rec)
            print(
                f"  seed={seed}: "
                f"atomic(R2={rec['atomic_r2']:.4f}, MSE={rec['atomic_mse']:.5f}) "
                f"familiar(R2={rec['familiar_r2']:.4f}, MSE={rec['familiar_mse']:.5f}) "
                f"heldout(R2={rec['heldout_r2']:.4f}, MSE={rec['heldout_mse']:.5f}) "
                f"depth3(R2={rec['depth3_r2']:.4f}, MSE={rec['depth3_mse']:.5f})"
            )

        gate_eval = evaluate_gate(records, working_cfg["gates"])
        agg = gate_eval["aggregate"]
        print(
            f"[Round {round_idx} Aggregate] gate_passed={gate_eval['gate_passed']} | "
            f"atomic_r2={agg['atomic_r2_mean']:.4f}±{agg['atomic_r2_std']:.4f} "
            f"(mse={agg['atomic_mse_mean']:.5f}±{agg['atomic_mse_std']:.5f}) | "
            f"familiar_r2={agg['familiar_r2_mean']:.4f}±{agg['familiar_r2_std']:.4f} "
            f"(mse={agg['familiar_mse_mean']:.5f}±{agg['familiar_mse_std']:.5f}) | "
            f"heldout_r2={agg['heldout_r2_mean']:.4f}±{agg['heldout_r2_std']:.4f} | "
            f"depth3_r2={agg['depth3_r2_mean']:.4f}±{agg['depth3_r2_std']:.4f}"
        )

        history_entry: dict[str, Any] = {
            "round": round_idx,
            "gate_passed": gate_eval["gate_passed"],
            "underfit": gate_eval["underfit"],
            "heldout_too_high": gate_eval["heldout_too_high"],
            "checks": copy.deepcopy(gate_eval["checks"]),
            "aggregate": copy.deepcopy(agg),
            "actions": [],
        }

        if gate_eval["gate_passed"] or round_idx >= max_rounds:
            calibration_history.append(history_entry)
            summary = _write_round_outputs(
                res_dir=res_dir,
                cfg=working_cfg,
                seeds=seeds,
                records=records,
                gate_eval=gate_eval,
                calibration_round=round_idx,
                calibration_history=calibration_history,
            )
            if not gate_eval["gate_passed"] and round_idx >= max_rounds:
                print(
                    f"[Phase 1 Diagnostics] Gate remained outside threshold after {round_idx} "
                    f"calibration round(s): checks={gate_eval['checks']}"
                )
            return summary

        next_cfg, actions, next_underfit_step, changed = apply_calibration_step(
            working_cfg, gate_eval, underfit_step
        )
        history_entry["actions"] = actions
        calibration_history.append(history_entry)
        print(f"[Round {round_idx} -> {round_idx + 1} Calibration] actions={actions}")

        if not changed:
            summary = _write_round_outputs(
                res_dir=res_dir,
                cfg=working_cfg,
                seeds=seeds,
                records=records,
                gate_eval=gate_eval,
                calibration_round=round_idx,
                calibration_history=calibration_history,
            )
            print("[Phase 1 Diagnostics] No further guardrail-compliant adjustments available; stopping.")
            return summary

        working_cfg = next_cfg
        underfit_step = next_underfit_step
        round_idx += 1

        if isolated:
            save_config(working_cfg, base_dir / "bhna_v1_calibrated.yaml")
        else:
            save_config(working_cfg, config_path)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Phase 1 General Cloud across 5 seeds with R4 gate calibration."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to BHNA YAML config (default: bhna/configs/bhna_v1.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional isolated root directory for checkpoints/ and results/ (never mutates --config).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional explicit checkpoint output directory.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Optional explicit results output directory.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional override list of seeds (default from config).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for training.epochs.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional override for training.device (e.g. cpu, mps).",
    )
    parser.add_argument(
        "--max-calibration-rounds",
        type=int,
        default=None,
        help="Optional override for gates.max_calibration_rounds.",
    )
    parser.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Disable R4 auto-calibration (run round 0 only).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_config(args.config)
    run_phase1(
        cfg=cfg,
        config_path=args.config,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        seeds_override=args.seeds,
        epochs_override=args.epochs,
        device_override=args.device,
        max_calibration_rounds_override=args.max_calibration_rounds,
        no_calibrate=args.no_calibrate,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
