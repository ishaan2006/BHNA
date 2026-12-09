#!/usr/bin/env python3
"""Amendment A6 learned-routing baselines: train, select, evaluate, summarize.

Arms:
  - moe_top1  (arm_index 0, top_k=1, aux_coef=0.01)
  - moe_top2  (arm_index 1, top_k=2, aux_coef=0.01)
  - fusion_e2 (arm_index 2, frozen E2 specialists + zero-init fusion, aux_coef=0.0)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bhna.admission import AdmissionQueue  # noqa: E402
from bhna.chain_eval import (  # noqa: E402
    DEPTHS,
    chain_predict,
    generator_spec,
    make_chain_sets,
    score,
    slope,
)
from bhna.data import NUM_ACTIVE_OPS, compute_r2, encode_sample  # noqa: E402
from bhna.dense_control import a2_verdict, select_epoch, steps_per_epoch  # noqa: E402
from bhna.io import load_checkpoint, save_checkpoint, sha256_file  # noqa: E402
from bhna.routing_baselines import FusionE2, SubstrateMoE, train_routed  # noqa: E402
from bhna.specialist_training import CHECKPOINT_EPOCHS, make_atomic_stream  # noqa: E402

EXPERIMENT_ID = "bhna_v1_a6_routing"
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
ARMS: tuple[str, ...] = ("moe_top1", "moe_top2", "fusion_e2")
ARM_CONFIG: dict[str, dict[str, Any]] = {
    "moe_top1": {"arm_index": 0, "top_k": 1, "aux_coef": 0.01, "active_units": 200},
    "moe_top2": {"arm_index": 1, "top_k": 2, "aux_coef": 0.01, "active_units": 240},
    "fusion_e2": {"arm_index": 2, "top_k": None, "aux_coef": 0.0, "active_units": 400},
}
DEFAULT_CHECKPOINT_DIR = ROOT / "checkpoints" / "a6_routing"
DEFAULT_OUT = ROOT / "results" / "a6_routing"
DEFAULT_PARENT_DIR = ROOT / "checkpoints"
DEFAULT_QUEUE = ROOT / "campaign" / "queue"
DEFAULT_E1_SELECTION = ROOT / "results" / "e1_final" / "selection.json"
DEFAULT_E2_SELECTION = ROOT / "results" / "e2" / "selection.json"
DEFAULT_A4_DIR = ROOT / "results" / "a4_eval"
DEFAULT_A1_DIR = ROOT / "results" / "a1_chain"
VERDICT_DEPTHS: tuple[int, ...] = (2, 8)
N_EVAL_ATOMIC = 4000
_CHECKPOINT_NAME = re.compile(r"^ep(\d+)\.pt$")

_VERDICT_RELABEL: dict[str, str] = {
    "Specialization beyond capacity": "Specialists better",
    "Capacity explains the A1 gain": "Equivalent",
    "Dense better": "MoE better",
    "Inconclusive": "Inconclusive",
}


def relabel_a6_verdict(raw_verdict: str) -> str:
    """Map ``a2_verdict`` labels to Amendment A6 labels."""
    if raw_verdict not in _VERDICT_RELABEL:
        raise ValueError(f"unexpected a2_verdict label {raw_verdict!r}")
    return _VERDICT_RELABEL[raw_verdict]


def _load_eval_module():
    path = ROOT / "scripts" / "03b_eval_chains.py"
    spec = importlib.util.spec_from_file_location("eval_chains_03b", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


EVAL = _load_eval_module()


def resolve_device(name: str) -> str:
    if name == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "cpu":
        return "cpu"
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("--device mps requested but MPS is not available")
        return "mps"
    raise ValueError(f"unknown device {name!r}")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _build_arm_model(
    arm: str,
    seed: int,
    *,
    parent_dir: Path,
    e1_selection: Path,
    e2_selection: Path,
) -> tuple[nn.Module, dict[str, Any], str]:
    parent = EVAL.load_parent(parent_dir, seed)
    masks, mask_sha = EVAL.load_e1_mask(e1_selection, seed)
    if arm in ("moe_top1", "moe_top2"):
        model = SubstrateMoE(EVAL.build_substrate(parent), masks, seed, top_k=ARM_CONFIG[arm]["top_k"])
        return model, parent, mask_sha
    if arm == "fusion_e2":
        entry, reason = EVAL.e2_seed_entry(e2_selection, seed)
        if entry is None:
            raise RuntimeError(f"seed{seed}: E2 specialists unavailable ({reason})")
        specialists = EVAL.load_seed_specialists(
            seed=seed, parent=parent, e1_selection=e1_selection, seed_entry=entry, e2_base=Path(e2_selection).parent,
        )
        return FusionE2(specialists), parent, mask_sha
    raise ValueError(f"unknown arm {arm!r}")


def _routed_step_fn(model: nn.Module) -> Callable[[Tensor, Tensor, Tensor], Tensor]:
    """Return a chain_predict step function calling ``model(encode_sample(...))``."""

    @torch.no_grad()
    def step(prev: Tensor, op: Tensor, p: Tensor) -> Tensor:
        zeros = torch.zeros((prev.shape[0], 4), dtype=prev.dtype, device=prev.device)
        enc = encode_sample(prev, op, p, 6, zeros)
        return model(enc)

    return step


def _eval_atomic(model: nn.Module, seed: int) -> tuple[dict[str, dict[str, float]], list[float], float | None]:
    model.eval()
    atomic: dict[str, dict[str, float]] = {}
    eval_r2: list[float] = []
    eval_x_by_op: dict[int, Tensor] = {}
    with torch.no_grad():
        for op in range(NUM_ACTIVE_OPS):
            x, y = make_atomic_stream(op, seed, "eval", N_EVAL_ATOMIC)
            eval_x_by_op[op] = x
            pred = model(x)
            r2 = float(compute_r2(y, pred))
            eval_r2.append(r2)
            mse = float(((pred - y) ** 2).mean().item())
            target_var = float(y.var(dim=0, unbiased=False).mean().item())
            rel_mse = mse / max(target_var, 1e-12)
            atomic[str(op)] = {
                "r2": r2,
                "mse": mse,
                "target_var": target_var,
                "rel_mse": rel_mse,
                "log10_rel_mse": float(math.log10(max(rel_mse, 1e-12))),
            }
    purity = float(model.routing_purity(eval_x_by_op)) if hasattr(model, "routing_purity") else None
    return atomic, eval_r2, purity


def _latest_checkpoint(ckpt_dir: Path) -> tuple[int, Path] | None:
    if not ckpt_dir.exists():
        return None
    found: list[tuple[int, Path]] = []
    for path in ckpt_dir.iterdir():
        m = _CHECKPOINT_NAME.match(path.name)
        if m:
            found.append((int(m.group(1)), path))
    if not found:
        return None
    return max(found, key=lambda item: item[0])


def _load_epoch_records(out_dir: Path, seed: int, arm: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    pat = re.compile(rf"^seed{seed}_{re.escape(arm)}_ep(\d+)\.json$")
    found = sorted((int(m.group(1)), p) for p in out_dir.glob(f"seed{seed}_{arm}_ep*.json") if (m := pat.match(p.name)))
    for _, rec_path in found:
        records.append(json.loads(rec_path.read_text()))
    return records


def run_seed_arm(
    seed: int,
    arm: str,
    *,
    device: str,
    checkpoint_dir: Path,
    out_dir: Path,
    parent_dir: Path,
    queue_dir: Path,
    e1_selection: Path,
    e2_selection: Path,
    _test_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    out_path = out_dir / f"seed{seed}_{arm}.json"
    ckpt_dir = checkpoint_dir / f"seed{seed}" / arm
    if out_path.exists():
        existing = json.loads(out_path.read_text())
        sel_ep = int(existing["epoch"])
        if (ckpt_dir / f"ep{sel_ep}.pt").exists():
            return existing

    cfg = ARM_CONFIG[arm]
    queue = AdmissionQueue(queue_dir, max_jobs=1, threads_per_job=1)
    job_id = queue.acquire(owner="03g_routing_baselines", job_id=f"a6_{arm}_s{seed}_{int(time.time())}")
    status, detail = "failed", "not finished"
    try:
        model, parent, mask_sha = _build_arm_model(
            arm, seed, parent_dir=parent_dir, e1_selection=e1_selection, e2_selection=e2_selection
        )
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        latest = _latest_checkpoint(ckpt_dir)
        resume_state = (load_checkpoint(latest[1], config=parent["config"], parent_checkpoint=parent["path"])
                        if latest is not None else None)

        def on_checkpoint(epoch: int, metrics: dict[str, Any], state: dict[str, Any]) -> None:
            ckpt_path = ckpt_dir / f"ep{epoch}.pt"
            if not ckpt_path.exists():
                save_checkpoint(ckpt_path, {**state, "seed": seed, "arm": arm, "mask_sha256": mask_sha, "metrics": metrics},
                                config=parent["config"], parent_checkpoint=parent["path"])
            rec_path = out_dir / f"seed{seed}_{arm}_ep{epoch}.json"
            _write_json(rec_path, {"seed": seed, "arm": arm, "epoch": epoch, **metrics})

        train_routed(
            model,
            seed,
            device,
            on_checkpoint,
            resume=resume_state,
            arm_index=cfg["arm_index"],
            aux_coef=cfg["aux_coef"],
            _test_config=_test_config,
        )

        records = _load_epoch_records(out_dir, seed, arm)
        sel = select_epoch(records)
        sel_epoch = int(sel["epoch"])
        sel_ckpt = ckpt_dir / f"ep{sel_epoch}.pt"

        eval_model, _, _ = _build_arm_model(
            arm, seed, parent_dir=parent_dir, e1_selection=e1_selection, e2_selection=e2_selection
        )
        ckpt_data = load_checkpoint(sel_ckpt, config=parent["config"], parent_checkpoint=parent["path"])
        eval_model.load_state_dict(ckpt_data["model_state_dict"])
        eval_model.to("cpu")
        eval_model.eval()

        atomic, eval_r2, purity = _eval_atomic(eval_model, seed)
        chain_sets = make_chain_sets(seed)
        step_fn = _routed_step_fn(eval_model)
        depths_out: dict[str, dict[str, float]] = {}
        for d in DEPTHS:
            cs = chain_sets[d]
            pred = chain_predict(step_fn, cs)
            depths_out[str(d)] = score(cs.y, pred)
        chain_slope = float(slope({int(d): v["log10_fvu"] for d, v in depths_out.items()}))

        result: dict[str, Any] = {
            "seed": seed,
            "arm": arm,
            "arm_index": cfg["arm_index"],
            "epoch": sel_epoch,
            "flagged": sel["flag"] is not None,
            "flag_reason": sel["flag"],
            "mean_val_atomic_r2": sel["mean_val_atomic_r2"],
            "eval_atomic_r2": eval_r2,
            "atomic": atomic,
            "routing_purity": purity,
            "active_units": cfg["active_units"],
            "trainable_params": int(trainable_params),
            "depths": depths_out,
            "slope": chain_slope,
            "checkpoint_sha256": sha256_file(sel_ckpt),
            "parent_checkpoint_sha256": parent["sha256"],
            "mask_sha256": mask_sha,
            "updates": steps_per_epoch(6 * 60_000) * sel_epoch,
        }
        _write_json(out_path, result)
        status, detail = "succeeded", f"epoch {sel_epoch}"
        return result
    except BaseException as exc:
        detail = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        queue.finish(job_id, status, detail)


def _read_spec_alloc_depths(a4_dir: Path, seed: int) -> dict[str, float]:
    data = json.loads((a4_dir / f"seed{seed}.json").read_text())
    return {d: float(v["log10_fvu"]) for d, v in data["depths"].items()}


def _read_spec_e2_depths(a1_dir: Path, seed: int) -> dict[str, float]:
    data = json.loads((a1_dir / f"seed{seed}.json").read_text())
    return {d: float(v["log10_fvu"]) for d, v in data["arms"]["specialist_chain"]["depths"].items()}


def _contrast_by_depth(
    lhs_by_seed: Mapping[int, Mapping[str, float]],
    rhs_by_seed: Mapping[int, Mapping[str, float]],
    seeds: list[int],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for d in DEPTHS:
        ds = str(d)
        diffs = [float(lhs_by_seed[s][ds]) - float(rhs_by_seed[s][ds]) for s in seeds]
        out[ds] = EVAL.paired_stats(diffs)
    return out


def build_summary(
    records_by_arm: Mapping[str, Mapping[int, Mapping[str, Any]]],
    seeds: list[int],
    *,
    a4_dir: Path,
    a1_dir: Path,
    skip_comparators: bool = False,
) -> dict[str, Any]:
    arms_summary: dict[str, Any] = {}
    for arm, by_seed in records_by_arm.items():
        depths_summary: dict[str, Any] = {}
        for d in DEPTHS:
            ds = str(d)
            vals = [float(by_seed[s]["depths"][ds]["log10_fvu"]) for s in seeds]
            depths_summary[ds] = EVAL.describe(vals)
        purities = [float(by_seed[s]["routing_purity"]) for s in seeds if by_seed[s].get("routing_purity") is not None]
        first_rec = by_seed[seeds[0]]
        arms_summary[arm] = {
            "depths": depths_summary,
            "slope": EVAL.describe([float(by_seed[s]["slope"]) for s in seeds]),
            "routing_purity": EVAL.describe(purities) if purities else None,
            "active_units": first_rec["active_units"],
            "trainable_params": first_rec["trainable_params"],
        }

    contrasts: dict[str, Any] = {}
    verdicts: dict[str, str] = {}
    if not skip_comparators:
        spec_alloc_depths = {s: _read_spec_alloc_depths(a4_dir, s) for s in seeds}
        spec_e2_depths = {s: _read_spec_e2_depths(a1_dir, s) for s in seeds}

        if "moe_top1" in records_by_arm:
            moe1_depths = {s: {d: float(v["log10_fvu"]) for d, v in records_by_arm["moe_top1"][s]["depths"].items()} for s in seeds}
            contrasts["spec_alloc_minus_moe_top1"] = _contrast_by_depth(spec_alloc_depths, moe1_depths, seeds)
            contrasts["spec_e2_minus_moe_top1"] = _contrast_by_depth(spec_e2_depths, moe1_depths, seeds)
        if "moe_top2" in records_by_arm:
            moe2_depths = {s: {d: float(v["log10_fvu"]) for d, v in records_by_arm["moe_top2"][s]["depths"].items()} for s in seeds}
            contrasts["spec_alloc_minus_moe_top2"] = _contrast_by_depth(spec_alloc_depths, moe2_depths, seeds)
        if "fusion_e2" in records_by_arm:
            fus_depths = {s: {d: float(v["log10_fvu"]) for d, v in records_by_arm["fusion_e2"][s]["depths"].items()} for s in seeds}
            contrasts["spec_alloc_minus_fusion_e2"] = _contrast_by_depth(spec_alloc_depths, fus_depths, seeds)

        if "spec_alloc_minus_moe_top1" in contrasts and len(seeds) >= 2:
            for d in VERDICT_DEPTHS:
                ds = str(d)
                verdicts[ds] = relabel_a6_verdict(a2_verdict(contrasts["spec_alloc_minus_moe_top1"][ds]))

    return {
        "experiment_id": EXPERIMENT_ID,
        "git_sha": EVAL.git_sha(),
        "seeds": seeds,
        "generator_spec": generator_spec(),
        "arms": arms_summary,
        "contrasts": contrasts,
        "primary_verdict": verdicts,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Amendment A6 learned-routing baselines")
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--parent-dir", type=Path, default=DEFAULT_PARENT_DIR)
    p.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    p.add_argument("--e1-selection", type=Path, default=DEFAULT_E1_SELECTION)
    p.add_argument("--e2-selection", type=Path, default=DEFAULT_E2_SELECTION)
    p.add_argument("--a4-dir", type=Path, default=DEFAULT_A4_DIR)
    p.add_argument("--a1-dir", type=Path, default=DEFAULT_A1_DIR)
    p.add_argument("--no-comparators", action="store_true", help="Skip A4/A1 comparator loading in summary.")
    p.add_argument("--tiny", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    torch.set_num_threads(1)
    args = build_parser().parse_args(argv)
    device = resolve_device(args.device)
    test_cfg = {"epochs": 2, "n_train": 512, "n_eval": 256, "checkpoints": (1, 2)} if args.tiny else None
    records_by_arm: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in args.arms}
    for seed in args.seeds:
        for arm in args.arms:
            t0 = time.perf_counter()
            rec = run_seed_arm(
                seed,
                arm,
                device=device,
                checkpoint_dir=args.checkpoint_dir,
                out_dir=args.out,
                parent_dir=args.parent_dir,
                queue_dir=args.queue,
                e1_selection=args.e1_selection,
                e2_selection=args.e2_selection,
                _test_config=test_cfg,
            )
            records_by_arm[arm][seed] = rec
            print(f"[a6] seed={seed} arm={arm} epoch={rec['epoch']} elapsed={time.perf_counter() - t0:.2f}s")

    summary = build_summary(
        records_by_arm,
        list(args.seeds),
        a4_dir=args.a4_dir,
        a1_dir=args.a1_dir,
        skip_comparators=args.no_comparators,
    )
    _write_json(args.out / "summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
