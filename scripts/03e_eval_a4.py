#!/usr/bin/env python3
"""Evaluate Amendment A4 (difficulty-aware specialist widths) on chains and atomic streams."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bhna.chain_eval import (  # noqa: E402
    chain_predict,
    make_chain_sets,
    score,
    specialist_step,
)
from bhna.specialist_training import make_atomic_stream  # noqa: E402
from bhna.dense_control import a2_verdict  # noqa: E402
from bhna.io import load_checkpoint, load_legacy_phase1_checkpoint, sha256_file  # noqa: E402
from bhna.specialists import ALLOCATION_A4, Specialist  # noqa: E402
from bhna.substrate import BHNASubstrate  # noqa: E402

NUM_ACTIVE_OPS = 6
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_A4_SELECTION = ROOT / "results" / "a4_spec" / "selection.json"
DEFAULT_E1_SELECTION = ROOT / "results" / "e1_final" / "selection.json"
DEFAULT_OUT_DIR = ROOT / "results" / "a4_eval"
DEFAULT_PARENT_DIR = ROOT / "checkpoints"
DEFAULT_A2_DIR = ROOT / "results" / "a2_dense"
DEFAULT_A3_DIR = ROOT / "results" / "a3_late_op"
DEFAULT_A1_DIR = ROOT / "results" / "a1_chain"

VERDICT_RELABEL: dict[str, str] = {
    "Specialization beyond capacity": "Specialists better",
    "Capacity explains the A1 gain": "Equivalent",
    "Dense better": "Dense better",
    "Inconclusive": "Inconclusive",
}


def _load_03b_helpers() -> tuple[Any, Any]:
    path = ROOT / "scripts" / "03b_eval_chains.py"
    spec = importlib.util.spec_from_file_location("eval_chains_03b", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.paired_stats, mod.describe


paired_stats, describe = _load_03b_helpers()


def relabel_a2_verdict(raw_verdict: str) -> str:
    if raw_verdict not in VERDICT_RELABEL:
        raise ValueError(f"unexpected a2_verdict {raw_verdict!r}")
    return VERDICT_RELABEL[raw_verdict]


def _resolve_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    if p.is_absolute() or p.exists():
        return p
    return base_dir / p


def _linear_slope(depths: list[int], values: list[float]) -> float:
    n = len(depths)
    mx = sum(depths) / n
    my = sum(values) / n
    num = sum((x - mx) * (y - my) for x, y in zip(depths, values))
    den = sum((x - mx) ** 2 for x in depths)
    return float(num / den) if den > 0 else 0.0


def load_e1_mask(e1_selection: Path, seed: int) -> tuple[dict[str, torch.Tensor], str]:
    data = json.loads(Path(e1_selection).read_text(encoding="utf-8"))
    matches = [e for e in data["selected_masks_by_seed"] if int(e["seed"]) == seed]
    if len(matches) != 1:
        raise ValueError(f"E1 selection has {len(matches)} mask entries for seed {seed}")
    entry = matches[0]
    mask_path = Path(entry["mask_path"])
    expected_sha = str(entry["mask_sha256"])
    actual_sha = sha256_file(mask_path)
    if actual_sha != expected_sha:
        raise ValueError(f"seed {seed}: E1 mask SHA256 mismatch ({mask_path})")
    masks = torch.load(mask_path, map_location="cpu", weights_only=True)
    return masks, actual_sha


def load_a4_seed_specialists(
    *,
    seed: int,
    parent_dir: Path,
    e1_selection: Path,
    seed_entry: Mapping[str, Any],
    a4_base: Path,
    specialist_cls: Any = Specialist,
) -> dict[int, Specialist]:
    parent_path = Path(parent_dir) / f"phase1_general_seed{seed}.pt"
    parent_payload = load_legacy_phase1_checkpoint(parent_path, seed=seed)
    config = parent_payload["config"]
    masks, mask_sha = load_e1_mask(e1_selection, seed)
    epoch = int(seed_entry["epoch"])
    by_op = {int(s["op"]): s for s in seed_entry["specialists"]}
    if set(by_op) != set(range(NUM_ACTIVE_OPS)):
        raise ValueError(f"seed {seed}: A4 selection must list ops 0..{NUM_ACTIVE_OPS - 1}")

    specialists: dict[int, Specialist] = {}
    for op in range(NUM_ACTIVE_OPS):
        entry = by_op[op]
        cp = _resolve_path(str(entry["checkpoint_path"]), a4_base)
        actual_sha = sha256_file(cp)
        if actual_sha != str(entry["checkpoint_sha256"]):
            raise ValueError(f"seed {seed} op {op}: checkpoint SHA256 mismatch ({cp})")
        data = load_checkpoint(cp, config=config, parent_checkpoint=parent_path)
        for key, expected in (("seed", seed), ("op", op), ("epoch", epoch), ("mask_sha256", mask_sha)):
            if data.get(key) != expected:
                raise ValueError(f"seed {seed} op {op}: checkpoint {key}={data.get(key)!r}, expected {expected!r}")
        substrate = BHNASubstrate(config)
        substrate.load_state_dict(parent_payload["model_state_dict"], strict=True)
        model = specialist_cls(substrate, masks, op, seed, private=ALLOCATION_A4[op])
        model.load_state_dict(data["model_state_dict"], strict=True)
        specialists[op] = model.float().eval()
    return specialists


def _read_dense_joint_depths(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(d): float(v["log10_fvu"]) for d, v in data["depths"].items()}


def _read_gated_depths(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(d): float(v["log10_fvu"]) for d, v in data["arms"]["gated"]["chains"].items()}


def _read_spec_e2_depths(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(d): float(v["log10_fvu"]) for d, v in data["arms"]["specialist_chain"]["depths"].items()}


def evaluate_seed(
    *,
    seed: int,
    specialists: Mapping[int, Specialist],
    epoch: int,
    flagged: bool,
    flag_reason: str | None = None,
    atomic_n: int = 4000,
) -> dict[str, Any]:
    chain_sets = make_chain_sets(seed)
    step_fn = specialist_step(specialists)
    depths_out: dict[str, dict[str, float]] = {}
    depth_keys = sorted(chain_sets.keys())
    with torch.no_grad():
        for d in depth_keys:
            cs = chain_sets[d]
            pred = chain_predict(step_fn, cs)
            depths_out[str(d)] = score(cs.y, pred)

        atomic_out: dict[str, dict[str, float]] = {}
        for op in range(NUM_ACTIVE_OPS):
            x, y = make_atomic_stream(op, seed, "eval", atomic_n)
            pred = specialists[op](x)
            mse = float((pred - y).pow(2).mean().item())
            target_var = float(y.var(dim=0, unbiased=False).mean().item())
            rel_mse = mse / max(target_var, 1e-12)
            atomic_out[str(op)] = {
                "mse": mse,
                "target_var": target_var,
                "rel_mse": rel_mse,
                "log10_rel_mse": float(math.log10(max(rel_mse, 1e-12))),
            }

    slope = _linear_slope(depth_keys, [depths_out[str(d)]["log10_fvu"] for d in depth_keys])
    return {
        "seed": seed,
        "epoch": epoch,
        "flagged": flagged,
        "flag_reason": flag_reason,
        "depths": depths_out,
        "slope": slope,
        "atomic": atomic_out,
    }


def _contrast_summary(
    spec_by_seed: Mapping[int, Mapping[str, Any]],
    comp_by_seed: Mapping[int, Mapping[str, float]],
    depths: list[int],
) -> dict[str, Any]:
    out: dict[str, Any] = {"depths": {}}
    spec_slopes: list[float] = []
    comp_slopes: list[float] = []
    for d in depths:
        ds = str(d)
        diffs = [float(spec_by_seed[s]["depths"][ds]["log10_fvu"]) - float(comp_by_seed[s][ds]) for s in spec_by_seed]
        out["depths"][ds] = paired_stats(diffs)
    for s in spec_by_seed:
        spec_slopes.append(float(spec_by_seed[s]["slope"]))
        comp_slopes.append(_linear_slope(depths, [float(comp_by_seed[s][str(d)]) for d in depths]))
    out["slope"] = paired_stats([a - b for a, b in zip(spec_slopes, comp_slopes)])
    return out


def build_summary(
    *,
    seed_results: Mapping[int, Mapping[str, Any]],
    a2_dir: Path | None = None,
    a3_dir: Path | None = None,
    a1_dir: Path | None = None,
    no_comparators: bool = False,
) -> dict[str, Any]:
    seeds = sorted(seed_results.keys())
    first_depths = sorted(int(d) for d in seed_results[seeds[0]]["depths"].keys())

    spec_alloc_depths = {
        str(d): describe([float(seed_results[s]["depths"][str(d)]["log10_fvu"]) for s in seeds])
        for d in first_depths
    }
    spec_alloc_slope = describe([float(seed_results[s]["slope"]) for s in seeds])

    if no_comparators:
        contrasts: dict[str, Any] = {}
        verdicts: dict[str, Any] = {}
    else:
        dense_by_seed = {s: _read_dense_joint_depths(Path(a2_dir) / f"seed{s}.json") for s in seeds}
        gated_by_seed = {s: _read_gated_depths(Path(a3_dir) / f"seed{s}.json") for s in seeds}
        e2_by_seed = {s: _read_spec_e2_depths(Path(a1_dir) / f"seed{s}.json") for s in seeds}

        c_dense = _contrast_summary(seed_results, dense_by_seed, first_depths)
        c_gated = _contrast_summary(seed_results, gated_by_seed, first_depths)
        c_e2 = _contrast_summary(seed_results, e2_by_seed, first_depths)

        contrasts = {
            "spec_alloc_minus_dense_joint": c_dense,
            "spec_alloc_minus_gated": c_gated,
            "spec_alloc_minus_spec_e2": c_e2,
        }
        verdicts = {}
        for d in (2, 8):
            ds = str(d)
            raw = a2_verdict(c_dense["depths"][ds])
            verdicts[ds] = {"raw_verdict": raw, "verdict": relabel_a2_verdict(raw)}

    return {
        "amendment": "A4",
        "seeds": seeds,
        "selected_epochs": {str(s): int(seed_results[s]["epoch"]) for s in seeds},
        "flags": {
            str(s): {"flagged": bool(seed_results[s]["flagged"]), "reason": seed_results[s].get("flag_reason")}
            for s in seeds
        },
        "spec_alloc": {"depths": spec_alloc_depths, "slope": spec_alloc_slope},
        "contrasts": contrasts,
        "primary_verdict": verdicts,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate Amendment A4 specialists.")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--a4-selection", type=Path, default=DEFAULT_A4_SELECTION)
    p.add_argument("--e1-selection", type=Path, default=DEFAULT_E1_SELECTION)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--parent-dir", type=Path, default=DEFAULT_PARENT_DIR)
    p.add_argument("--a2-dir", type=Path, default=DEFAULT_A2_DIR)
    p.add_argument("--a3-dir", type=Path, default=DEFAULT_A3_DIR)
    p.add_argument("--a1-dir", type=Path, default=DEFAULT_A1_DIR)
    p.add_argument("--no-comparators", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    selection = json.loads(args.a4_selection.read_text(encoding="utf-8"))
    by_seed = {int(e["seed"]): e for e in selection.get("seeds", [])}
    args.out.mkdir(parents=True, exist_ok=True)

    seed_results: dict[int, dict[str, Any]] = {}
    for seed in args.seeds:
        if seed not in by_seed:
            raise ValueError(f"seed {seed} missing from {args.a4_selection}")
        entry = by_seed[seed]
        specs = load_a4_seed_specialists(
            seed=seed,
            parent_dir=args.parent_dir,
            e1_selection=args.e1_selection,
            seed_entry=entry,
            a4_base=args.a4_selection.parent,
        )
        flagged = bool(entry.get("flagged", not entry.get("selected", True)))
        res = evaluate_seed(
            seed=seed,
            specialists=specs,
            epoch=int(entry["epoch"]),
            flagged=flagged,
            flag_reason=entry.get("reason"),
        )
        seed_results[seed] = res
        (args.out / f"seed{seed}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    summary = build_summary(
        seed_results=seed_results,
        a2_dir=args.a2_dir,
        a3_dir=args.a3_dir,
        a1_dir=args.a1_dir,
        no_comparators=args.no_comparators,
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
